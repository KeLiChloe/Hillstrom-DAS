#!/usr/bin/env bash
set -euo pipefail

HILLSTROM_COSTS=(0.005 0.006 0.007 0.008)
CRITEO_COSTS=(0.00025 0.0005 0.00075 0.001)
LEVELS=(2 3 4 5 6 7 8)
export JOBS="${JOBS:-8}"   # Concurrent seed × μ tasks, one cost at a time.
export EXP_ROOT=exp_jan_scale RESUME=1
unset MU_MODEL_TYPE MU_MODEL_TYPES N_SIM FIXED_M

case "${1:-}" in
    hillstrom) costs=("${HILLSTROM_COSTS[@]}") ;;
    criteo)    costs=("${CRITEO_COSTS[@]}") ;;
    *) echo "Usage: bash $0 hillstrom|criteo" >&2; exit 2 ;;
esac
export DATASET="$1"
cd "$(dirname "${BASH_SOURCE[0]}")"

for cost in "${costs[@]}"; do
    echo "[$DATASET] cost=$cost | M=${LEVELS[*]} | JOBS=$JOBS"
    TREATMENT_COST="$cost" bash run_splitting_ablation.sh --levels "${LEVELS[@]}"
done
