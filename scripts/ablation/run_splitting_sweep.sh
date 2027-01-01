#!/usr/bin/env bash
set -euo pipefail

levels=(2 3 4 5 6 7 8)
case "${1:-}" in
    hillstrom|criteo)
        # M4 was already run separately for the original default fractions.
        if [[ -z "${SAMPLE_FRAC:-}" ]]; then levels=(2 3 5 6 7 8); fi
        ;;
    lazada) ;;
    *) echo "Usage: bash $0 hillstrom|criteo|lazada" >&2; exit 2 ;;
esac
export DATASET="$1"
export EXP_ROOT=exp_jan_scale TREATMENT_COST=0 RESUME=1
export JOBS="${JOBS:-4}"
unset MU_MODEL_TYPE MU_MODEL_TYPES N_SIM

cd "$(dirname "${BASH_SOURCE[0]}")"
exec bash run_splitting_ablation.sh --levels "${levels[@]}"
