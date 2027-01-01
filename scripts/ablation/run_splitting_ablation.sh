#!/usr/bin/env bash
set -euo pipefail

export DATASET="${DATASET:-hillstrom}"   # hillstrom, criteo or lazada
export EXP_ROOT="${EXP_ROOT:-exp_jan_scale}"
# SAMPLE_FRAC selects the main sample checkpoint (defaults: hillstrom 1, criteo 0.10, lazada 0.25).
export FIXED_M="${FIXED_M:-4}"           # Fixed-M arms. M=1 is also checked.
export TREATMENT_COST="${TREATMENT_COST:-0}"
export JOBS="${JOBS:-4}"                 # Concurrent seed × μ tasks
export RESUME="${RESUME:-1}"
# N_SIM unset uses all common seeds. MU_MODEL_TYPES unset uses all 8 models.

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec "${PYTHON:-python3}" scripts/ablation/run_splitting_ablation.py "$@"
