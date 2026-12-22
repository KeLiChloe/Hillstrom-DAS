#!/usr/bin/env bash
set -euo pipefail

# Always run from repo root (this file lives in scripts/).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

EXP_ROOT="${EXP_ROOT:-exp_fixed_split}"
DATASET="${DATASET:-criteo}"
default_target=conversion
if [[ "$DATASET" == lazada ]]; then
    default_target=response
fi
TARGET="${TARGET:-$default_target}"
# Fraction of the experiment pool (Hillstrom 51,200, Criteo 1,258,164, Lazada 145,336).
SAMPLE_FRAC="${SAMPLE_FRAC:-0.05}"
PILOT_FRAC="${PILOT_FRAC:-0.40}"
MU_MODEL_TYPE="${MU_MODEL_TYPE:-lightgbm_reg}"
VALUE_TYPE="${VALUE_TYPE:-auto}"
# MST and clustering baselines only.
BASELINE_ACTION_METHOD="${BASELINE_ACTION_METHOD:-${ACTION_METHOD:-logistic}}"
SEED_SEQUENCE="${SEED_SEQUENCE:-1088}"
N_SIM="${N_SIM:-50}"
N_FOLDS_DAMS="${N_FOLDS_DAMS:-5}"
MU_CROSSFIT_FOLDS="${MU_CROSSFIT_FOLDS:-}"
MAX_JOBS="${MAX_JOBS:-6}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Positive costs from the August Criteo sweep.
COST_VALUES="${COST_VALUES:-0.0005 0.001 0.0015 0.002 0.0025 0.0030}"

ALGO_LIST=(
    dast-logistic-action
    dast-dim-action
    dast-dr-action
    causal_forest_1000
    mst-dams
    mst
    clr
    kmeans
    gmm
    t_learner
    s_learner
    x_learner
    dr_learner
    policytree
    uniform
)
OUTDIR="${EXP_ROOT}/${DATASET}/${TARGET}/${MU_MODEL_TYPE}/treatment_cost_with_fixed_${SAMPLE_FRAC}_sample_frac_${PILOT_FRAC}_pilot_frac"
MU_CROSSFIT_ARGS=()
if [[ -n "${MU_CROSSFIT_FOLDS}" ]]; then
    if [[ ! "${MU_CROSSFIT_FOLDS}" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
        echo 'MU_CROSSFIT_FOLDS must be an integer >= 2.' >&2
        exit 2
    fi
    OUTDIR="${OUTDIR}_mu_crossfit_${MU_CROSSFIT_FOLDS}"
    MU_CROSSFIT_ARGS=(--mu-crossfit-folds "${MU_CROSSFIT_FOLDS}")
fi

if [[ ! "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] MAX_JOBS must be a positive integer." >&2
    exit 2
fi
if (( BASH_VERSINFO[0] < 5 || (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1) )); then
    echo "[ERROR] This script requires Bash 5.1 or newer." >&2
    exit 2
fi

read -r -a costs <<< "${COST_VALUES//$'\n'/ }"
declare -A seen_tags=()
for cost in "${costs[@]}"; do
    if [[ ! "$cost" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
        echo "[ERROR] Invalid treatment cost: $cost" >&2
        exit 2
    fi
    cost_tag="${cost/./p}"
    if [[ -n "${seen_tags[$cost_tag]:-}" ]]; then
        echo "[ERROR] Duplicate treatment cost: $cost" >&2
        exit 2
    fi
    seen_tags[$cost_tag]=1
done

export LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p "${OUTDIR}"
echo "[INFO] outdir=${OUTDIR}"
echo "[INFO] cost grid: ${COST_VALUES}"
echo "[INFO] max parallel jobs: ${MAX_JOBS}"

declare -A running=()
running_count=0
failed=0
wait_for_cost() {
    local pid status=0
    wait -n -p pid "${!running[@]}" || status=$?
    if [[ -z "${pid:-}" ]]; then
        # A worker may already have exited before wait -n sees it.
        local -a pids=("${!running[@]}")
        pid="${pids[0]}"
        status=0
        wait "$pid" || status=$?
    fi
    if (( status == 0 )); then
        echo "[DONE] ${running[$pid]}"
    else
        echo "[ERROR] ${running[$pid]} failed (exit $status)." >&2
        failed=1
    fi
    unset 'running[$pid]'
    running_count=$((running_count - 1))
}

stop_workers() {
    if (( running_count > 0 )); then
        kill -TERM "${!running[@]}" 2>/dev/null || true
        wait "${!running[@]}" 2>/dev/null || true
    fi
}
trap 'stop_workers; exit 130' INT
trap 'stop_workers; exit 143' TERM

for cost in "${costs[@]}"; do
    cost_tag="${cost/./p}"
    outpath="${OUTDIR}/treatment_cost_${cost_tag}.pkl"

    echo "[RUN ] treatment_cost=${cost} -> ${outpath}"
    "${PYTHON_BIN}" -u run_sims.py \
        --mu_model_type "${MU_MODEL_TYPE}" \
        --value_type "${VALUE_TYPE}" \
        --seed_sequence "${SEED_SEQUENCE}" \
        --dataset "${DATASET}" \
        --target "${TARGET}" \
        --sample_frac "${SAMPLE_FRAC}" \
        --pilot_frac "${PILOT_FRAC}" \
        --action_method "${BASELINE_ACTION_METHOD}" \
        --treatment_cost "${cost}" \
        --N_sim "${N_SIM}" \
        --n_folds_dams "${N_FOLDS_DAMS}" \
        "${MU_CROSSFIT_ARGS[@]}" \
        --algo_list "${ALGO_LIST[@]}" \
        --outpath "${outpath}" &
    running[$!]="treatment_cost=${cost}"
    running_count=$((running_count + 1))
    if (( running_count >= MAX_JOBS )); then
        wait_for_cost
    fi
done
while (( running_count > 0 )); do
    wait_for_cost
done
exit "$failed"
