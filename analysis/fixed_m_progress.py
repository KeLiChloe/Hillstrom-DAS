"""One shared progress row per pending seed. Only its worker writes to it."""
from multiprocessing import RawArray

POLICIES = ("DAS", "MST", "K-Means", "GMM", "CLR")
STAGES = ("μ", *POLICIES)
_rows = None


def allocate(seeds):
    # The first cell is the current stage (0 = idle), followed by completed counts.
    return {seed: RawArray("i", len(STAGES) + 1) for seed in seeds}


def initialize(rows):
    global _rows
    _rows = rows


def track(seed, stage, *, finished=False):
    if _rows is None:
        return
    row = _rows[seed]
    if finished:
        row[STAGES.index(stage) + 1] += 1
    elif stage is None:
        row[0] = 0
    else:
        row[0] = STAGES.index(stage) + 1


def groups(rows, cached, total, models, sizes):
    result = []
    for i, stage in enumerate(STAGES, start=1):
        units = models if stage == "μ" else models * sizes
        done = cached * units + sum(row[i] for row in rows.values())
        workers = sum(row[0] == i for row in rows.values())
        state = "complete" if done == total * units else ("running" if workers else "waiting")
        result.append(dict(algorithms=[stage], done=done, total=total * units,
                           workers=workers, state=state))
    return result
