"""Fixed target M, DiM actions, zero cost. Read sample checkpoints without modifying them."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis import diagnose_fixed_m as fm
from analysis import plot_fixed_m_diagnostics as plots
from analysis import fixed_m_progress as monitor
from experiment_progress import report
import pandas as pd
import numpy as np


def compute(job, path, config_id):
    ds, seed, runs = job
    with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
        raw = fm.cohort(ds, seed, runs[0][0]["sample_frac"])
        rows = fm.calculate(ds, seed, runs, raw, fixed_only=True)
    frame = pd.DataFrame(rows, columns=fm.COLS).drop(columns="root_action")
    validate(frame, job)
    frame["config_id"] = config_id
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def validate(frame, job):
    ds, seed, runs = job
    models = [p["mu_model_type"] for p, _ in runs]
    expected = pd.MultiIndex.from_product([[ds], models, [seed], plots.COLORS, fm.MS])
    actual = frame.set_index(["dataset", "mu", "seed", "policy", "M"]).index
    if (not actual.is_unique or len(actual) != len(expected) or len(expected.difference(actual))
            or not np.isfinite(frame[["aipw", "root_aipw", "segments"]]).all().all()
            or (frame.segments < 1).any()
            or not np.allclose(frame.loc[frame.M == 1, "aipw"],
                               frame.loc[frame.M == 1, "root_aipw"], atol=1e-12, rtol=0)):
        raise ValueError(f"Invalid fixed-M results for {ds}, seed {seed}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    env = os.environ.get
    parser.add_argument("--dataset", default=env("DATASET", "hillstrom"), choices=list(fm.UNIFORM))
    parser.add_argument("--exp-root", type=Path, default=env("EXP_ROOT", "exp_jan_scale"))
    parser.add_argument("--jobs", type=int, default=env("JOBS", "4"))
    parser.add_argument("--n-sim", type=int, default=env("N_SIM"))
    parser.add_argument("--resume", type=int, choices=[0, 1], default=env("RESUME", "1"))
    parser.add_argument("--mu", nargs="+", default=env("MU_MODEL_TYPES", env("MU_MODEL_TYPE", "")).split())
    args = parser.parse_args()
    if not __debug__ or args.dataset not in fm.UNIFORM or args.jobs < 1 or args.resume not in (0, 1):
        parser.error("Use normal Python mode, hillstrom or criteo, JOBS >= 1 and RESUME=0 or 1")
    jobs = fm.inputs(args.dataset, exp_root=args.exp_root, mu_types=args.mu)
    if args.n_sim is not None and not 1 <= args.n_sim <= len(jobs):
        parser.error(f"N_SIM must be 1..{len(jobs)} for the common completed seeds")
    jobs = jobs[:args.n_sim]
    configs = [p for p, _ in jobs[0][2]]
    for p in configs:
        # Use one CLR configuration across all outcome models.
        p.update(clr_num_tries=fm.DEFAULT_CLR_TRIES, clr_warm_start=fm.DEFAULT_CLR_WARM_START)
    fields = ("mu_model_type", "ope_mu_hparams", "min_leaf_size", "value_type",
              "pilot_frac", "sample_frac", "cohort_size", "clr_num_tries", "clr_warm_start")
    signature = [{k: p[k] for k in fields} for p in configs]
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode())
    # Keep cache identity inside each seed CSV, independent of the report layout.
    digest.update(str(fm.MS).encode())
    for source in ("analysis/diagnose_fixed_m.py", "segmentation.py", "segmentation_fit.py",
                   "clr.py", "dast.py", "dast_prefix.py", "mst.py", "estimation.py",
                   "data_utils.py", "cohort_split.py", "evaluation.py", "outcome_model.py"):
        content = (fm.ROOT / source).read_bytes()
        if source == "analysis/diagnose_fixed_m.py":
            # Monitoring hooks do not affect fits. Preserve pre-monitor seed signatures.
            content = b"".join(line for line in content.splitlines(keepends=True)
                               if not line.lstrip().startswith((b"track(seed,", b"from analysis.fixed_m_progress import ")))
        digest.update(content)
    output = args.exp_root / "ablation" / "fixed_M" / args.dataset
    cache = output / "seeds"
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"Fixed M is already running in {output}")
        run(args, jobs, configs, output, digest.hexdigest())


def run(args, jobs, configs, output, config_id):
    paths = {job[1]: output / "seeds" / f"{job[1]}.csv" for job in jobs}

    rows = {}
    cached = 0

    def progress(done, phase, complete=False):
        report("Fixed M 实验", output / "fixed_M_curves.pdf", args.dataset, "conversion",
               f"{len(configs)} 个 μ", done, len(jobs),
               f"M = 1–8 · 5 个算法 · DiM · AIPW · {phase}", complete=complete,
               groups=monitor.groups(rows, cached, len(jobs), len(configs), len(fm.MS)))

    progress(0, "检查 seed 缓存")
    pending = []
    frames = {}
    for job in jobs:
        path = paths[job[1]]
        if not args.resume or not path.exists():
            pending.append(job)
            continue
        frame = pd.read_csv(path, float_precision="round_trip")
        if "config_id" not in frame or not frame.pop("config_id").eq(config_id).all():
            raise ValueError(f"Different Fixed M configuration in {path}. "
                             "Use RESUME=0 to recompute or choose a separate experiment root.")
        validate(frame, job)
        frames[job[1]] = frame
    cached = done = len(jobs) - len(pending)
    rows = monitor.allocate(job[1] for job in pending)
    print(f"{output} | {len(configs)} models | {done}/{len(jobs)} seeds cached", flush=True)
    if pending:
        progress(done, f"并行上限 {min(args.jobs, len(pending))} 个 seed")
        if args.dataset == "criteo":
            fm.du.read_criteo_data("conversion", source="local")
        with ProcessPoolExecutor(min(args.jobs, len(pending)), initializer=monitor.initialize,
                                 initargs=(rows,)) as pool:
            futures = {pool.submit(compute, job, paths[job[1]], config_id): job[1] for job in pending}
            while futures:
                finished, _ = wait(futures, timeout=2, return_when=FIRST_COMPLETED)
                for future in finished:
                    seed = futures.pop(future)
                    future.result()
                    done += 1
                    print(f"{done}/{len(jobs)} seed={seed}", flush=True)
                progress(done, "各算法按 seed × μ × M 统计")
    progress(done, "汇总并绘图")
    for job in pending:
        part = pd.read_csv(paths[job[1]], float_precision="round_trip")
        if not part.pop("config_id").eq(config_id).all():
            raise ValueError(f"Unexpected seed configuration in {paths[job[1]]}")
        validate(part, job)
        frames[job[1]] = part
    fixed = pd.concat([frames[job[1]] for job in jobs], ignore_index=True)
    fixed["delta_bp"] = (fixed.aipw - fixed.root_aipw) * 10000
    fixed["reached_M"] = fixed.segments == fixed.M
    fixed.to_csv(output / "paired_values.csv", index=False)
    plots.fixed_contrasts(fixed, output)
    plots.curve_plot(fixed, output)
    progress(done, "绘图完成", complete=True)
    print(output / "fixed_M_curves.pdf")


if __name__ == "__main__":
    main()
