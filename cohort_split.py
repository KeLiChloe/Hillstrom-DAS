"""Fixed row partitions of the canonical scikit-uplift datasets."""
from decimal import Decimal
from functools import lru_cache

import numpy as np


SPLIT_SEED = 42
LAZADA_TEST_SHA256 = "1eec5f10b838ca3a43f6ccaf1b7af9260e300be36df452be58ee6678d7e1a326"
# (source rows, tuning rows). Criteo's source is already the 10% release.
PARTITIONS = {
    "hillstrom": (64_000, 12_800),
    "criteo": (1_397_960, 69_898),
    "lazada": (181_669, 36_333),
}


def split_metadata(dataset, *, full_cohort=False):
    total, tuning = PARTITIONS[dataset]
    metadata = {
        "dataset": dataset, "source_rows": total, "tuning_rows": tuning,
        "experiment_rows": total - tuning, "seed": SPLIT_SEED,
        "method": "sklift_pcg64_permutation_v1",
    }
    if dataset == "lazada":
        metadata.update(source="lazada_randomized_test", source_sha256=LAZADA_TEST_SHA256)
    if full_cohort:
        if dataset != "hillstrom":
            raise ValueError("The full cohort is only supported for Hillstrom.")
        metadata.update(experiment_rows=total, includes_tuning_rows=True,
                        method="sklift_full_cohort_v1")
    return metadata


def cohort_size(dataset, sample_frac, *, tuning=False, full_cohort=False):
    if full_cohort:
        if dataset != "hillstrom" or tuning or sample_frac != 1:
            raise ValueError("The full cohort requires Hillstrom experiment sampling with sample_frac=1.")
        return PARTITIONS[dataset][0]
    if not 0 < sample_frac <= 1:
        raise ValueError("sample_frac must be in (0, 1].")
    total, held_out = PARTITIONS[dataset]
    size = int((held_out if tuning else total - held_out) * Decimal(str(sample_frac)))
    if size < 1:
        raise ValueError("sample_frac selects no rows.")
    return size


@lru_cache(maxsize=len(PARTITIONS))
def _partition_order(dataset):
    total, _ = PARTITIONS[dataset]
    order = np.random.Generator(np.random.PCG64(SPLIT_SEED)).permutation(total)
    order.setflags(write=False)
    return order


def cohort_indices(dataset, source_rows, sample_frac, seed, *, tuning=False, full_cohort=False):
    """Select original row positions. Only the within-partition shuffle uses the run seed."""
    total, held_out = PARTITIONS[dataset]
    if source_rows != total:
        raise ValueError(f"{dataset}: expected {total} source rows, found {source_rows}")
    order = _partition_order(dataset)
    pool = order if full_cohort else (order[:held_out] if tuning else order[held_out:])
    size = cohort_size(dataset, sample_frac, tuning=tuning, full_cohort=full_cohort)
    return np.random.default_rng(seed).choice(pool, size=size, replace=False)


def sample_sweep_fraction(params):
    """Use the held-out pool as a common denominator for the sample-size sweep."""
    fraction = float(params["sample_frac"])
    split = params.get("data_split") or {}
    if split.get("includes_tuning_rows"):
        fraction *= split["experiment_rows"] / split_metadata(params["dataset"])["experiment_rows"]
    return fraction


def comparable_sample_splits(first, second):
    if first == second:
        return True
    hillstrom_splits = (split_metadata("hillstrom"), split_metadata("hillstrom", full_cohort=True))
    return first in hillstrom_splits and second in hillstrom_splits


def validate_tuning_partition(payload, dataset, target):
    current = split_metadata(dataset)
    allowed = [current]
    if dataset == "lazada" and target == "response":
        # The shared parameter file also accepts the original fixed pool.
        allowed.append(dict(current, tuning_rows=72_667, experiment_rows=109_002))
    if payload.get("data_split") not in allowed or payload.get("target") != target:
        raise ValueError(
            f"Incompatible tuning data for {dataset}/{target}. "
            "Run python scripts/finetune/finetune_mu.py on the fixed tuning partition first."
        )
