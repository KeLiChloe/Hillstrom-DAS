"""Small atomic snapshots for the local web monitor. No experiment data is exported."""
import hashlib
import json
import os
from pathlib import Path
import socket
import time

ROOT = Path(__file__).resolve().parent
DIRECTORY = ROOT / "logs" / "monitor"



def report(stage, output, dataset, target, model, done, total, detail, *, complete=False, groups=None):
    """Logging errors should never interrupt a fit or a checkpoint."""
    try:
        path = Path(output).resolve()
        name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
        key = hashlib.sha256(f"{stage}|{path}|{model}".encode()).hexdigest()[:24]
        pid = os.getpid()
        snapshot = dict(
            pid=pid, host=socket.gethostname(), updated=time.time(),
            start_ticks=Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
            stage=stage, output=name, dataset=dataset, target=target, model=model,
            done=int(done), total=int(total), detail=detail, complete=bool(complete),
        )
        if groups is not None:
            snapshot["groups"] = groups
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        tmp = DIRECTORY / f".{key}.{pid}.tmp"
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        tmp.replace(DIRECTORY / f"{key}.json")
    except (OSError, ValueError, TypeError, IndexError):
        pass


def simulation_progress(data, stage="模拟实验", *, group_states=None, group_counts=None,
                        group_workers=None):
    p = data["params"]
    done = len(data["results"])
    total = p["N_sim"]
    detail = (f"样本 {p['sample_frac']:.2%} · N={p['cohort_size']:,} · pilot {p['pilot_frac']:.0%} · "
              f"cost {p['treatment_cost']:g} · {p['value_type']} · "
              f"{p['action_method']} · 已尝试 {p['attempts_used']} 次")
    groups = None
    if p.get("algorithm_groups"):
        states = group_states or {}
        counts = group_counts or {}
        workers = group_workers or {}
        groups = [
            dict(algorithms=algorithms, done=counts.get(tuple(algorithms), done), total=total,
                 workers=workers.get(tuple(algorithms), 0),
                 state=states.get(tuple(algorithms), "complete" if done >= total else "waiting"))
            for algorithms in p["algorithm_groups"]
        ]
    else:
        detail += " · " + ", ".join(p["ALGO_LIST"])
    report(stage, p["out_path"], p["dataset"], p["target_col"], p["mu_model_type"],
           done, total, detail, complete=done >= total, groups=groups)
