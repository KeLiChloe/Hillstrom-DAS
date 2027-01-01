#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    hillstrom|criteo) levels=(2 3 5 6 7 8); export DATASET="$1" ;;
    lazada) levels=(2 3 4 5 6 7 8); export DATASET="$1" ;;
    *) echo "Usage: bash $0 hillstrom|criteo|lazada" >&2; exit 2 ;;
esac
export EXP_ROOT=exp_jan_scale TREATMENT_COST=0 RESUME=1
export JOBS="${JOBS:-4}"
unset MU_MODEL_TYPE MU_MODEL_TYPES N_SIM

cd "$(dirname "${BASH_SOURCE[0]}")"
exec bash run_splitting_ablation.sh --levels "${levels[@]}"
