#!/usr/bin/env bash
set -euo pipefail

# Leave empty to inherit scripts/run_sample_frac.sh, or set defaults here.
export DATASET="${DATASET:-}"             # hillstrom, criteo, lazada
export TARGET="${TARGET:-}"               # conversion, visit, response
export MU_MODEL_TYPE="${MU_MODEL_TYPE:-}" # e.g. lightgbm_reg, xgboost_clf, logistic

# EXP_ROOT contains the original runs. COMPARISON_ROOT overrides the new output root.
# Default: --split-tie-break wss uses WSS reduction within and across leaves.
# --split-tie-break mixed uses the original variance reduction at both levels.
mode=--dast-comparison
if [[ "${1:-}" == --report-only ]]; then
    mode=--dast-report
    shift
fi
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_sample_frac.sh" "$mode" "$@"
