"""Process-shared, disposable cache for deterministic fits, never OPE or DAMS scores."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import fcntl
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import pickle
import sys
import tempfile
from time import perf_counter
import warnings
import zlib

import numpy as np
import scipy
import sklearn


@dataclass
class _Session:
    directory: Path
    defer_busy: bool = False
    adjustment: float = 0.
    hits: int = 0
    misses: int = 0


_session = ContextVar("shared_fits", default=None)


class FitBusy(Exception):
    """A scheduler can retry this group after the indicated lock is released."""


def fit_lock_busy(path):
    """Probe the writer, including the case where it died without publishing."""
    try:
        with open(path, "rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except OSError:
        # Let the worker handle missing or inaccessible cache files as usual.
        pass
    return False


def digest(*values):
    """Include dtype, shape, layout and original row order. Never round floats."""
    h = hashlib.blake2b(digest_size=32)
    for value in values:
        if isinstance(value, np.ndarray) and not value.dtype.hasobject:
            h.update(b"A")
            h.update(pickle.dumps((value.dtype, value.shape, value.strides), protocol=5))
            if value.size:
                h.update(memoryview(np.ascontiguousarray(value)).cast("B"))
        else:
            h.update(b"P")
            h.update(pickle.dumps(value, protocol=5))
    return h.hexdigest()


@lru_cache(maxsize=1)
def _version():
    root = Path(__file__).parent
    files = ("shared_fits", "run_sims", "segmentation", "segmentation_fit", "scoring",
             "estimation", "mst", "dast", "dast_prefix", "clr", "policytree", "causal_forest",
             "data_utils", "evaluation", "outcome_model")
    threads = tuple(os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                               "OPENBLAS_NUM_THREADS"))
    return digest(sys.version, sys.executable, np.__version__, scipy.__version__, sklearn.__version__, threads,
                  *(root.joinpath(name + ".py").read_bytes() for name in files))


@lru_cache(maxsize=2)
def _forest_version(kind):
    from causal_forest import GRF_NUM_THREADS, ro
    packages = ("grf", "policytree") if kind == "policytree" else ("grf",)
    return (GRF_NUM_THREADS, str(ro.r("R.version.string")[0]),
            *(str(ro.r(f'as.character(packageVersion("{pkg}"))')[0]) for pkg in packages))


@contextmanager
def shared_fits(directory, dataset, target, seed, *, defer_busy=False):
    state = None
    if directory:
        path = Path(directory) / _version() / digest(dataset, target, int(seed))
        state = _Session(path, defer_busy=defer_busy)
    token = _session.set(state)
    try:
        yield state
    finally:
        _session.reset(token)


def enabled():
    return _session.get() is not None


def cost_sweep():
    return os.environ.get("DAS_COST_SWEEP") == "1"


def take_adjustment():
    """Replace lock waits and cache I/O with the original computation time once."""
    state = _session.get()
    if state is None:
        return 0.
    seconds, state.adjustment = state.adjustment, 0.
    return seconds


def _read(path):
    data = path.read_bytes()
    if len(data) < 32 or hashlib.blake2b(data[32:], digest_size=32).digest() != data[:32]:
        raise ValueError("invalid fit cache checksum")
    return pickle.loads(zlib.decompress(data[32:]))


def _publish(path, value):
    data = zlib.compress(pickle.dumps(value, protocol=5), level=1)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(hashlib.blake2b(data, digest_size=32).digest())
            tmp.write(data)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def cached(kind, inputs, compute):
    """Single writer per key. Exceptions from the fit itself always propagate."""
    state = _session.get()
    if state is None:
        return compute()
    started = perf_counter()
    if kind in {"policytree", "causal-forest"}:
        inputs = (*inputs, _forest_version(kind))
    name = digest(kind, *inputs)
    path = state.directory / f"{kind}-{name}.fit"
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = path.with_suffix(".lock").open("a")
    except OSError as exc:
        warnings.warn(f"Fit cache unavailable, computing locally: {exc}")
        return compute()
    with lock:
        # A published file is immutable and atomically replaced. Concurrent
        # readers should not defer one another while decompressing a large fit.
        if state.defer_busy:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                try:
                    seconds, result = _read(path)
                except (ValueError, EOFError, pickle.UnpicklingError, zlib.error, OSError):
                    raise FitBusy(lock.name) from None
                state.hits += 1
                state.adjustment += seconds - (perf_counter() - started)
                return result
        else:
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            seconds, result = _read(path)
        except FileNotFoundError:
            pass
        except (ValueError, EOFError, pickle.UnpicklingError, zlib.error, OSError) as exc:
            warnings.warn(f"Rebuilding unreadable fit cache {path}: {exc}")
        else:
            state.hits += 1
            state.adjustment += seconds - (perf_counter() - started)
            return result
        state.misses += 1
        before_fit = perf_counter()
        result = compute()
        seconds = perf_counter() - before_fit
        try:
            _publish(path, (seconds, result))
        except OSError as exc:
            warnings.warn(f"Could not persist fit cache {path}: {exc}")
        state.adjustment += seconds - (perf_counter() - started)
        return result
