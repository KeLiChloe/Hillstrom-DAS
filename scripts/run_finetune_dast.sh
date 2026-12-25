#!/usr/bin/env bash
# Joint DAST value_type and min_leaf_size tuning after finetune_mu.py.
# Save both grids and the selected pair for each outcome model.
#
# Usage:
#   ./scripts/run_finetune_dast.sh
#       → all Hillstrom and Criteo targets × μ types present in each hparams JSON
#   DATASET=lazada ./scripts/run_finetune_dast.sh
#       → randomized test pool, target=response
#   DATASET=hillstrom ./scripts/run_finetune_dast.sh
#   DATASET=hillstrom TARGET=conversion ./scripts/run_finetune_dast.sh
#   MU_MODEL_TYPE=lightgbm_reg ./scripts/run_finetune_dast.sh
#   MU_MODEL_TYPES="lightgbm_reg mlp_reg" ./scripts/run_finetune_dast.sh
#   DATASET=hillstrom TARGET=conversion MU_MODEL_TYPE=lightgbm_reg \
#       TUNE=logistic_action ./scripts/run_finetune_dast.sh
#
#   DATASET=criteo TARGET=conversion TUNE=logistic_action JOBS=4 bash scripts/run_finetune_dast.sh
# JOBS caps concurrent models. With one model it caps parallel outer CV folds instead.
# Optional: VALUE_TYPE LEAF_GRID ACTION_METHOD SEED N_FOLDS_DAMS
# LOGISTIC_C_GRID defaults to 0.01,0.1,1 in logistic_action mode.
# Tuning pools: Hillstrom 12,800; Criteo 139,796; Lazada randomized test 36,333.
set -euo pipefail

# Always run from repo root (this file lives in scripts/).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

JOBS="${JOBS:-1}"
if [[ ${1:-} == --jobs && $# == 2 ]]; then
    JOBS="$2"
elif (( $# )); then
    echo "Usage: bash scripts/run_finetune_dast.sh [--jobs N]" >&2
    exit 2
fi
if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[finetune_dast] JOBS must be a positive integer" >&2
    exit 2
fi
if (( JOBS > 1 )); then
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fi
# auto compares hybrid and dr on identical validation folds.
VALUE_TYPE="${VALUE_TYPE:-auto}"
# Comma-separated leaf sizes. Empty uses DEFAULT_LEAF_GRID in mu_hparams.py (5,10,20,50).
LEAF_GRID="${LEAF_GRID:-}"
ACTION_METHOD="${ACTION_METHOD:-diff_in_means}"
TREATMENT_COST="${TREATMENT_COST:-0}"
SEED="${SEED:-42}"
N_FOLDS_DAMS="${N_FOLDS_DAMS:-5}"
TUNE="${TUNE:-dast}"
case "$TUNE" in
    dast) tuning_args=(--leaf_grid "$LEAF_GRID") ;;
    logistic_action)
        ACTION_METHOD=logistic
        tuning_args=(--logistic-action-only --logistic-c-grid "${LOGISTIC_C_GRID:-0.01,0.1,1}")
        ;;
    *) echo "[finetune_dast] unknown TUNE=$TUNE (expected dast or logistic_action)" >&2; exit 2 ;;
esac

ALL_DATASETS=(hillstrom criteo)

DEFAULT_MU_MODEL_TYPES=(
    lightgbm_reg
    xgboost_reg
    xgboost_clf
    mlp_reg
    linear
    logistic
    lightgbm_clf
    mlp_clf
)

targets_for_dataset() {
    case "$1" in
        hillstrom) echo conversion visit spend ;;
        criteo) echo conversion visit ;;
        lazada) echo response ;;
        *)
            echo "[finetune_dast] unknown DATASET=$1" >&2
            return 1
            ;;
    esac
}

build_pairs() {
    local ds t
    PAIRS_LIST=()
    if [[ -n "${DATASET:-}" && -n "${TARGET:-}" ]]; then
        targets_for_dataset "${DATASET}" >/dev/null
        PAIRS_LIST=("${DATASET}:${TARGET}")
    elif [[ -n "${DATASET:-}" ]]; then
        for t in $(targets_for_dataset "${DATASET}"); do
            PAIRS_LIST+=("${DATASET}:${t}")
        done
    elif [[ -n "${TARGET:-}" ]]; then
        echo "[finetune_dast] TARGET alone is not supported; set DATASET too" >&2
        exit 1
    else
        for ds in "${ALL_DATASETS[@]}"; do
            for t in $(targets_for_dataset "${ds}"); do
                PAIRS_LIST+=("${ds}:${t}")
            done
        done
    fi
    if [[ ${#PAIRS_LIST[@]} -eq 0 ]]; then
        echo "[finetune_dast] empty pair list" >&2
        exit 1
    fi
}

# μ types present under models[] in hparams_separate/{ds}/{tgt}.json
models_in_hparams() {
    local ds="$1" tgt="$2"
    local path="hparams_separate/${ds}/${tgt}.json"
    if [[ ! -f "${path}" ]]; then
        return 1
    fi
    python - "${path}" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
models = payload.get("models") or {}
print(" ".join(sorted(models.keys())))
PY
}

build_pairs

if [[ -n "${MU_MODEL_TYPE:-}" ]]; then
    MU_REQUESTED=("${MU_MODEL_TYPE}")
elif [[ -n "${MU_MODEL_TYPES:-}" ]]; then
    # shellcheck disable=SC2206
    MU_REQUESTED=(${MU_MODEL_TYPES})
else
    MU_REQUESTED=("${DEFAULT_MU_MODEL_TYPES[@]}")
fi

echo "[finetune_dast] pairs=${PAIRS_LIST[*]}"
echo "[finetune_dast] requested_mu=${MU_REQUESTED[*]} tune=${TUNE} action=${ACTION_METHOD}"

fail_count=0
for pair in "${PAIRS_LIST[@]}"; do
    DATASET="${pair%%:*}"
    TARGET="${pair#*:}"
    if [[ "$TUNE" == logistic_action && "$TARGET" == spend ]]; then
        echo "[finetune_dast] SKIP ${DATASET}/${TARGET}: Logistic action tuning requires a binary outcome"
        continue
    fi
    hparams_path="hparams_separate/${DATASET}/${TARGET}.json"

    if [[ ! -f "${hparams_path}" ]]; then
        echo "[finetune_dast] SKIP ${DATASET}/${TARGET}: missing ${hparams_path} (run finetune_mu first)" >&2
        fail_count=$((fail_count + 1))
        continue
    fi

    available_str="$(models_in_hparams "${DATASET}" "${TARGET}" || true)"
    if [[ -z "${available_str}" ]]; then
        echo "[finetune_dast] SKIP ${DATASET}/${TARGET}: no models[] in ${hparams_path}" >&2
        fail_count=$((fail_count + 1))
        continue
    fi
    # shellcheck disable=SC2206
    available=(${available_str})

    # spend is continuous: classifiers are not tuned by finetune_mu and must not run.
    MU_CANDIDATES=("${MU_REQUESTED[@]}")
    if [[ "${TARGET}" == "spend" ]]; then
        non_classifier_models=()
        for m in "${MU_CANDIDATES[@]}"; do
            case "${m}" in
                logistic|mlp_clf|lightgbm_clf|xgboost_clf)
                    echo "[finetune_dast] SKIP ${DATASET}/${TARGET} μ=${m} (classifier unused for spend)"
                    ;;
                *)
                    non_classifier_models+=("${m}")
                    ;;
            esac
        done
        MU_CANDIDATES=("${non_classifier_models[@]}")
    fi

    MU_LIST=()
    declare -A seen_models=()
    for m in "${MU_CANDIDATES[@]}"; do
        for a in "${available[@]}"; do
            if [[ "${m}" == "${a}" && ! -v "seen_models[$m]" ]]; then
                seen_models[$m]=1
                MU_LIST+=("${m}")
                break
            fi
        done
    done

    if [[ ${#MU_LIST[@]} -eq 0 ]]; then
        echo "[finetune_dast] SKIP ${DATASET}/${TARGET}: none of requested μ in models (${available_str})" >&2
        fail_count=$((fail_count + 1))
        continue
    fi

    echo ""
    echo "######################################################################"
    echo "[finetune_dast] PAIR ${DATASET}/${TARGET} mu=${MU_LIST[*]} (available=${available_str})"
    echo "######################################################################"

    fold_jobs=1
    if (( ${#MU_LIST[@]} == 1 )); then
        fold_jobs="$JOBS"
    fi
    command_args=(python -u finetune_dast.py
        --dataset "$DATASET" --target "$TARGET" --value_type "$VALUE_TYPE"
        --action_method "$ACTION_METHOD" --treatment_cost "$TREATMENT_COST"
        --seed "$SEED" --n_folds_dams "$N_FOLDS_DAMS" "${tuning_args[@]}"
        --jobs "$fold_jobs" --mu_model_type)
    if (( JOBS > 1 && ${#MU_LIST[@]} > 1 )); then
        # Run each model in a separate interpreter. No nested fold pool.
        echo "[finetune_dast] up to $JOBS concurrent models"
        if ! printf '%s\0' "${MU_LIST[@]}" | xargs -0 -n 1 -P "$JOBS" "${command_args[@]}"; then
            echo "[finetune_dast] one or more fits failed for $DATASET/$TARGET" >&2
            fail_count=$((fail_count + 1))
        fi
        continue
    fi
    for MU_MODEL_TYPE in "${MU_LIST[@]}"; do
        echo "[finetune_dast] START $DATASET/$TARGET μ=$MU_MODEL_TYPE"
        if "${command_args[@]}" "$MU_MODEL_TYPE"; then
            echo "[finetune_dast] DONE  $DATASET/$TARGET μ=$MU_MODEL_TYPE"
        else
            echo "[finetune_dast] FAIL  $DATASET/$TARGET μ=$MU_MODEL_TYPE (continue)" >&2
            fail_count=$((fail_count + 1))
        fi
    done
done

echo ""
if [[ "${fail_count}" -gt 0 ]]; then
    echo "[finetune_dast] finished with ${fail_count} failure(s)/skip(s)." >&2
    exit 1
fi
echo "[finetune_dast] all pairs × μ types finished."
