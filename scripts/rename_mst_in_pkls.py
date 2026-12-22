#!/usr/bin/env python3
"""Rename legacy MST-DAMS keys in trusted experiment PKLs. Defaults to preview."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import fcntl
import gzip
from hashlib import sha256
import os
from pathlib import Path
import pickle
import stat
import tempfile


REPO = Path(__file__).resolve().parents[1]
OLD = "mst"
NEW = "mst-dams"
BACKUP_SUFFIX = ".before-mst-rename"


def signature(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def load(path):
    with path.open("rb") as stream:
        compressed = stream.read(2) == b"\x1f\x8b"
        stream.seek(0)
        if compressed:
            with gzip.GzipFile(fileobj=stream) as gz:
                data = pickle.load(gz)
        else:
            data = pickle.load(stream)
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"{path}: expected an experiment checkpoint with results")
    return data, compressed


def mst_schema(data):
    """Distinguish old MST-DAMS from the current fixed-depth MST."""
    params = data.get("params", {})
    names = params.get("ALGO_LIST", ())
    rows = (row for row in data["results"] if isinstance(row, dict))
    legacy = current = has_dams = False
    for row in rows:
        block = row.get(OLD)
        if isinstance(block, dict):
            legacy |= "best_M" in block
            current |= "max_depth" in block and "best_M" not in block
        has_dams |= NEW in row
    if legacy and (current or has_dams or NEW in names):
        raise ValueError("ambiguous checkpoint contains both legacy and current MST keys")
    if legacy:
        return "legacy"
    if current or (OLD in names and NEW in names):
        return "current"
    if OLD in names and ("mst_fixed" in names or "mst_fixed_config" not in params):
        return "legacy"
    if has_dams or NEW in names:
        return "dams_only"
    return "unknown"


def rename_keys(obj):
    """Rename dictionary keys in result rows and nested implementation actions."""
    count = 0
    if isinstance(obj, dict):
        if OLD in obj:
            if NEW in obj:
                raise ValueError(f"cannot rename {OLD!r}; {NEW!r} already exists in the same record")
            obj[NEW] = obj.pop(OLD)
            count += 1
        for value in obj.values():
            count += rename_keys(value)
    elif isinstance(obj, (tuple, list)):
        for value in obj:
            count += rename_keys(value)
    return count


def rename_algorithm_names(names):
    if names is None:
        return None, 0
    if not isinstance(names, (list, tuple)):
        raise ValueError("expected an algorithm list")
    if OLD in names and NEW in names:
        raise ValueError("algorithm list already contains both MST keys")
    if OLD not in names:
        return names, 0
    renamed = [NEW if name == OLD else name for name in names]
    return type(names)(renamed), names.count(OLD)


def rename_checkpoint(data):
    count = rename_keys(data["results"])
    params = data.get("params", {})
    if "ALGO_LIST" in params:
        params["ALGO_LIST"], n = rename_algorithm_names(params["ALGO_LIST"])
        count += n
    groups = params.get("algorithm_groups")
    if groups is not None:
        updated = []
        for group in groups:
            renamed, n = rename_algorithm_names(group)
            updated.append(renamed)
            count += n
        params["algorithm_groups"] = type(groups)(updated)
    return count


def output_paths(roots):
    paths = set()
    for root in roots:
        if root.is_file() and root.suffix == ".pkl":
            candidates = [root]
        elif root.is_dir():
            candidates = root.rglob("*.pkl")
        else:
            raise ValueError(f"expected a PKL file or directory: {root}")
        for path in candidates:
            if path.is_symlink() or any(part.startswith(".") for part in path.relative_to(root.parent).parts):
                continue
            main = path.with_stem(path.stem.removesuffix("_stz"))
            paths.add(main.resolve())
    return sorted(paths)


@contextmanager
def migration_lock(main, apply):
    if not apply:
        yield
        return
    lock_dir = REPO / "logs" / "sample_frac_locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    name = sha256(os.fsencode(main)).hexdigest()
    with (lock_dir / name).open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("checkpoint is locked by an experiment") from exc
        yield


def pending_groups(main):
    return any(cache.is_dir() and any(cache.iterdir())
               for cache in main.parent.glob(f".{main.stem}.*.groups"))


def publish(changes, signatures):
    """Stage both outputs before replacing either and preserve original files."""
    with ExitStack() as cleanup:
        staged = {}
        for path, data, compressed in changes:
            backup = path.with_name(path.name + BACKUP_SUFFIX)
            if backup.is_symlink() or (backup.exists() and not backup.samefile(path)):
                raise ValueError(f"backup already exists: {backup}")
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".mst-rename-", delete=False) as stream:
                temporary = Path(stream.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                if compressed:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=stream, compresslevel=3) as gz:
                        pickle.dump(data, gz, protocol=4)
                else:
                    pickle.dump(data, stream, protocol=4)
            os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
            staged[path] = (temporary, backup)
        if any(signature(path) != before for path, before in signatures.items()):
            raise ValueError("checkpoint changed while the migration was preparing its output")
        for path, (_, backup) in staged.items():
            if not backup.exists():
                os.link(path, backup)
        for path, (temporary, _) in staged.items():
            os.replace(temporary, path)


def process(main, apply):
    if not main.is_file() or main.is_symlink():
        raise ValueError("STZ sidecar has no regular main checkpoint")
    side = main.with_stem(main.stem + "_stz")
    if side.is_symlink():
        raise ValueError("STZ sidecar is a symbolic link")
    with migration_lock(main, apply):
        paths = [main, side] if side.is_file() else [main]
        signatures = {path: signature(path) for path in paths}
        data, compressed = load(main)
        schema = mst_schema(data)
        if schema not in ("legacy", "dams_only"):
            return []
        changes = []
        if schema == "legacy" and rename_checkpoint(data):
            changes.append((main, data, compressed))
        if side in signatures:
            data, compressed = load(side)
            if rename_checkpoint(data):
                changes.append((side, data, compressed))
        if changes and apply:
            if pending_groups(main):
                raise ValueError("pending worker results exist; finish the run before migrating")
            publish(changes, signatures)
        return [path for path, _, _ in changes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="*", type=Path,
                        default=[REPO / "exp_nov", REPO / "exp_dec"],
                        help="Directories or main PKLs to migrate (default: exp_nov and exp_dec).")
    parser.add_argument("--apply", action="store_true", help="Write changes and retain original PKL backups.")
    args = parser.parse_args()
    try:
        paths = output_paths(args.roots)
    except ValueError as exc:
        parser.error(str(exc))
    changed = skipped = 0
    for path in paths:
        try:
            updated = process(path, args.apply)
        except (OSError, EOFError, ValueError, pickle.UnpicklingError) as exc:
            print(f"[SKIP] {path}: {exc}")
            skipped += 1
            continue
        for out in updated:
            label = "Updated" if args.apply else "Would update"
            print(f"[{label}] {out}")
            changed += 1
    print(f"{'Updated' if args.apply else 'Would update'} {changed} PKLs "
          f"across {len(paths)} checkpoints. Skipped {skipped} checkpoints.")
    return int(bool(skipped))


if __name__ == "__main__":
    raise SystemExit(main())
