"""Migrate a stopped, partially paired sweep to fast GMM and CLR."""

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import fcntl
import gzip
import hashlib
import os
from pathlib import Path
import pickle
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANGED_ALGORITHMS = {"gmm", "gmm_dams", "clr", "clr_dams"}


def load(path):
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_folder", type=Path, help="Folder containing the sample_frac checkpoints")
    args = parser.parse_args()
    folder = args.sweep_folder.expanduser().resolve()
    paths = sorted(path for path in folder.glob("sample_frac_*.pkl") if not path.stem.endswith("_stz"))
    if not paths:
        parser.error(f"No main sample_frac checkpoints in {folder}")
    with ExitStack() as locks:
        for path in paths:
            key = hashlib.sha256(os.fsencode(path)).hexdigest()
            lock = locks.enter_context(open(REPO_ROOT / "logs/sample_frac_locks" / key, "a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plans = []
        for path in paths:
            sidecar = path.with_stem(path.stem + "_stz")
            run_params = path.with_name(path.stem + "_run_params.json")
            main, side = load(path), load(sidecar)
            params = main["params"]
            if params.get("fast_clustering"):
                if params.get("gmm_covariance_type") != "diag":
                    raise ValueError(f"{path}: already using a different fast GMM covariance")
                print(f"{path.name}: already migrated")
                continue
            if main["results"] or side["results"]:
                raise ValueError(f"{path}: this migration requires all saved results to be in group parts")
            groups = [set(group) for group in params["algorithm_groups"]]
            affected = {i for i, group in enumerate(groups) if group & CHANGED_ALGORITHMS}
            if set().union(*(groups[i] for i in affected)) != CHANGED_ALGORITHMS:
                raise ValueError(f"{path}: expected separate GMM and CLR groups")
            cache = folder / f".{path.stem}.{params['group_cache_id']}.groups"
            if not cache.is_dir():
                raise ValueError(f"{path}: group cache missing: {cache}")
            new_token = uuid4().hex
            new_cache = folder / f".{path.stem}.{new_token}.groups"
            updates = dict(fast_clustering=True, gmm_covariance_type="diag", group_cache_id=new_token)
            for payload in (main, side):
                payload["params"].update(updates)
            plans.append((path, sidecar, run_params, main, side, cache, new_cache, affected))
        if not plans:
            return
        backup = folder / datetime.now().strftime(".before_fast_clustering_%Y%m%d_%H%M%S_%f")
        backup.mkdir()
        stage = backup / "staged"
        stage.mkdir()
        for path, sidecar, run_params, main, side, cache, new_cache, affected in plans:
            for original in (path, sidecar, run_params):
                os.link(original, backup / original.name)
            new_cache.mkdir()
            counts = Counter()
            for file in cache.iterdir():
                if file.suffix == ".inputs":
                    assert int(file.stem) in main["params"]["seed_plan"]
                    os.link(file, new_cache / file.name)
                    counts["inputs"] += 1
                elif file.suffix == ".part":
                    seed, group = map(int, file.stem.split("."))
                    assert seed in main["params"]["seed_plan"] and (cache / f"{seed}.inputs").is_file()
                    if group in affected:
                        counts["archived_clusters"] += 1
                    else:
                        os.link(file, new_cache / file.name)
                        counts["kept_groups"] += 1
            for dest, payload in ((path, main), (sidecar, side)):
                with gzip.open(stage / dest.name, "wb") as stream:
                    pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
                assert load(stage / dest.name)["params"]["group_cache_id"] == main["params"]["group_cache_id"]
            print(path.name, dict(counts), flush=True)
        for path, sidecar, _, _, _, cache, new_cache, _ in plans:
            for dest in (sidecar, path):
                (stage / dest.name).replace(dest)
            cache.rename(backup / cache.name)
        stage.rmdir()
        print("backup", backup)


if __name__ == "__main__":
    main()
