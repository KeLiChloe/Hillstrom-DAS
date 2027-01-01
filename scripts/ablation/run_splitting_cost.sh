#!/usr/bin/env bash
set -euo pipefail

HILLSTROM_COSTS=(0.005 0.006 0.007 0.008)
CRITEO_COSTS=(0.00025 0.0005 0.00075 0.001)
LAZADA_COSTS=(0.002 0.003 0.004 0.005)
LEVELS=(2 3 4 5 6 7 8)
# FIXED_M only restricts the fixed-size arms. DAMS still selects from 1–8.
if [[ -n "${FIXED_M:-}" ]]; then
    LEVELS=("$FIXED_M")
fi
export JOBS="${JOBS:-8}"   # Concurrent seed × μ tasks, each sharing fits across costs.
export EXP_ROOT=exp_jan_scale RESUME=1
unset MU_MODEL_TYPE MU_MODEL_TYPES N_SIM FIXED_M

case "${1:-}" in
    hillstrom) costs=("${HILLSTROM_COSTS[@]}") ;;
    criteo)    costs=("${CRITEO_COSTS[@]}") ;;
    lazada)    costs=("${LAZADA_COSTS[@]}") ;;
    *) echo "Usage: bash $0 hillstrom|criteo|lazada" >&2; exit 2 ;;
esac
export DATASET="$1"
cd "$(dirname "${BASH_SOURCE[0]}")"

echo "[$DATASET] costs=${costs[*]} | M=${LEVELS[*]} | JOBS=$JOBS"
exec bash run_splitting_ablation.sh --levels "${LEVELS[@]}" --costs "${costs[@]}"
