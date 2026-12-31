#!/usr/bin/env bash
set -euo pipefail

# Percentages use the experiment pool (Hillstrom 51,200, Criteo 1,328,062, Lazada 145,336).
EXP_ROOT="${EXP_ROOT:-exp_jan_scale}"
# Shared deterministic fits across μ runs. Set MU_CACHE_DIR="" to disable.
export MU_CACHE_DIR="${MU_CACHE_DIR-.mu_cache}"
# Reuse cost-independent fits across levels, keeping policy decisions separate.
export DAS_COST_SWEEP=1
DEFAULT_DATASET=criteo  # hillstrom, criteo or lazada
DEFAULT_TARGET=conversion  # conversion or visit. Lazada defaults to response.
CRITEO_SAMPLE_PCTS=(10)
HILLSTROM_SAMPLE_PCTS=(100)  # all includes the 12,800 tuning rows
LAZADA_SAMPLE_PCTS=(50)
MU_MODEL_TYPE="${MU_MODEL_TYPE:-xgboost_reg}" # e.g. lightgbm_reg, xgboost, logistic
N_SIM="${N_SIM:-50}"
MAX_JOBS="${MAX_JOBS:-6}"      # Treatment cost levels in parallel.
ALGO_JOBS="${ALGO_JOBS:-8}"     # Total concurrent tasks per cost.
GROUP_JOBS="${GROUP_JOBS:-4}"    # Concurrent seeds per algorithm group.
RESUME="${RESUME:-0}"           # Set to 1 to continue matching checkpoints.
SEED_SEQUENCE="${SEED_SEQUENCE:-1088}"
N_FOLDS_DAMS="${N_FOLDS_DAMS:-5}"
MU_CROSSFIT_FOLDS="${MU_CROSSFIT_FOLDS:-}"
ALGORITHMS=(
    # Each DAS variant runs in its own group.
    dast-logistic-action
    dast-dim-action
    dast-dr-action

    # All uniform policies share one group.
    uniform
)

# Treatment cost relative to the value of one conversion.
HILLSTROM_TREATMENT_COSTS=(
    0.001
    0.002
    0.003
    0.004
    0.005
    0.006
    0.007
    0.008
    0.009
    0.010
)

LAZADA_TREATMENT_COSTS=(
    0.002
    0.004
    0.006
    0.008
    0.010
    0.012
)

# Criteo conversion: sample more densely near zero and the uniform crossover.
CRITEO_TREATMENT_COSTS=(
    0.00025
    0.0005
    0.00075
    0.001
    0.0015
    0.0025
    0.005
)

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
DATASET="${DATASET:-$DEFAULT_DATASET}"
case "$DATASET" in
    criteo)
        PILOT_FRAC="${PILOT_FRAC:-0.50}"
        sample_pcts=("${CRITEO_SAMPLE_PCTS[@]}")
        TREATMENT_COSTS=("${CRITEO_TREATMENT_COSTS[@]}")
        default_step=5
        ;;
    hillstrom)
        PILOT_FRAC="${PILOT_FRAC:-0.50}"
        sample_pcts=("${HILLSTROM_SAMPLE_PCTS[@]}")
        TREATMENT_COSTS=("${HILLSTROM_TREATMENT_COSTS[@]}")
        default_step=25
        ;;
    lazada)
        sample_pcts=("${LAZADA_SAMPLE_PCTS[@]}")
        TREATMENT_COSTS=("${LAZADA_TREATMENT_COSTS[@]}")
        default_step=25
        DEFAULT_TARGET=response
        ;;
    *) echo "[ERROR] Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
PILOT_FRAC="${PILOT_FRAC:-0.40}"
TARGET="${TARGET:-$DEFAULT_TARGET}"
if [[ "$DATASET" == lazada && "$TARGET" != response ]]; then
    echo "[ERROR] Lazada uses TARGET=response." >&2
    exit 2
fi
# SAMPLE_FRAC accepts a single fraction for existing command lines.
if [[ -n "${SAMPLE_FRAC:-}" ]]; then
    if [[ ! "$SAMPLE_FRAC" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
        echo "[ERROR] Invalid SAMPLE_FRAC: $SAMPLE_FRAC" >&2
        exit 2
    fi
    sample_pcts=("$(awk -v frac="$SAMPLE_FRAC" 'BEGIN {print 100 * frac}')")
elif [[ -n "${SAMPLE_PCT_START:-}${SAMPLE_PCT_STEP:-}${SAMPLE_PCT_END:-}" ]]; then
    if [[ "${SAMPLE_PCT_START:-}" == all && "${SAMPLE_PCT_END:-all}" == all ]]; then
        sample_pcts=(all)
    else
        numeric_pcts=()
        for pct in "${sample_pcts[@]}"; do
            [[ "$pct" == all ]] || numeric_pcts+=("$pct")
        done
        last_index=$((${#numeric_pcts[@]} - 1))
        sample_range=$(seq "${SAMPLE_PCT_START:-${numeric_pcts[0]}}" \
            "${SAMPLE_PCT_STEP:-$default_step}" \
            "${SAMPLE_PCT_END:-${numeric_pcts[$last_index]}}")
        mapfile -t sample_pcts <<< "$sample_range"
    fi
fi
if (( ${#sample_pcts[@]} == 0 )); then
    echo "[ERROR] No sample percentages selected." >&2
    exit 2
fi
if [[ ! "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] MAX_JOBS must be a positive integer." >&2
    exit 2
fi
if [[ ! "$ALGO_JOBS" =~ ^[1-9][0-9]*$ || ! "$GROUP_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] ALGO_JOBS and GROUP_JOBS must be positive integers." >&2
    exit 2
fi
if (( MAX_JOBS > 1 && (BASH_VERSINFO[0] < 5 ||
    (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1)) )); then
    echo "[ERROR] Parallel runs require Bash 5.1 or newer." >&2
    exit 2
fi

default_python="$HOME/miniconda3/envs/hillstrom/bin/python3"
[[ -x "$default_python" ]] || default_python=python3
PYTHON_BIN="${PYTHON_BIN:-$default_python}"
python_prefix=$("$PYTHON_BIN" -c 'import sys
if sys.version_info < (3, 10):
    sys.exit("run_sims.py requires Python 3.10 or newer.")
print(sys.prefix)')
# Keep Python and R in the same environment and limit native thread pools.
export PATH="$python_prefix/bin:$PATH"
export LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# Resolve the parameter source once so all cost levels use the same file.
hparams_path=$("$PYTHON_BIN" - "$DATASET" "$TARGET" "$MU_MODEL_TYPE" "${VALUE_TYPE:-auto}" \
    "$N_FOLDS_DAMS" "${ALGORITHMS[@]}" <<'PY_PARAMS'
import sys
from das_variants import DAS_ACTIONS
from mu_hparams import load_logistic_action_c, logistic_action_key, resolve_experiment_hparams
from segmentation import DEFAULT_M_CANDIDATES

dataset, target, model, value_type, folds, *algorithms = sys.argv[1:]
path, _, _, leaf, value_type = resolve_experiment_hparams(
    dataset=dataset, target=target, mu_model_type=model, value_type=value_type,
    require_leaf=True,
)
if any(DAS_ACTIONS.get(algo) == "logistic" for algo in algorithms):
    key = logistic_action_key(model, value_type, value_type, 0, leaf, int(folds), DEFAULT_M_CANDIDATES)
    load_logistic_action_c(path, key)
print(path)
PY_PARAMS
)

common_args=(
    --dataset "$DATASET"
    --target "$TARGET"
    --mu_model_type "$MU_MODEL_TYPE"
    --mu_hparams_json "$hparams_path"
    --pilot_frac "$PILOT_FRAC"
    --seed_sequence "$SEED_SEQUENCE"
    --N_sim "$N_SIM"
    --n_folds_dams "$N_FOLDS_DAMS"
    --algo-jobs "$ALGO_JOBS"
    --group-jobs "$GROUP_JOBS"
    --value_type "${VALUE_TYPE:-auto}"
)
suffix=""
if [[ -n "$MU_CROSSFIT_FOLDS" ]]; then
    suffix+="_mu_crossfit_${MU_CROSSFIT_FOLDS}"
    common_args+=(--mu-crossfit-folds "$MU_CROSSFIT_FOLDS")
fi
if [[ -n "${DAMS_INNER_CROSSFIT_FOLDS:-}" ]]; then
    suffix+="_dams_inner_cf_${DAMS_INNER_CROSSFIT_FOLDS}"
    common_args+=(--dams-inner-crossfit-folds "$DAMS_INNER_CROSSFIT_FOLDS")
fi
if [[ "$DATASET" == criteo ]]; then
    criteo_source="${CRITEO_SOURCE:-sklift}"
    common_args+=(--criteo_source "$criteo_source")
    if [[ "$criteo_source" == local ]]; then
        criteo_csv="${CRITEO_CSV_PATH:-$PWD/data/criteo10.csv.gz}"
        if [[ ! -f "$criteo_csv" ]]; then
            echo "[ERROR] Local Criteo file not found: $criteo_csv" >&2
            exit 2
        fi
        common_args+=(--criteo_csv_path "$criteo_csv")
    fi
fi

if [[ -n "${COST_VALUES:-}" ]]; then
    read -r -a TREATMENT_COSTS <<< "${COST_VALUES//$'\n'/ }"
fi
if (( ${#TREATMENT_COSTS[@]} == 0 )); then
    echo "[ERROR] TREATMENT_COSTS must contain at least one cost." >&2
    exit 2
fi
declare -A seen_tags=()
for cost in "${TREATMENT_COSTS[@]}"; do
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

echo "[INFO] $DATASET / $TARGET | ${ALGORITHMS[*]} | $MU_MODEL_TYPE"
echo "[INFO] sample percentages: ${sample_pcts[*]} | costs: ${TREATMENT_COSTS[*]} ($N_SIM runs per pair)"
# The sample sweep already computes the other zero-cost policies.
# Explicit COST_VALUES remains an exact override, including a full zero if requested.
if [[ "$DATASET" == criteo && "$TARGET" == conversion && -z "${COST_VALUES:-}" &&
      " ${ALGORITHMS[*]} " == *" dast-logistic-action "* ]]; then
    TREATMENT_COSTS=(zero_logistic "${TREATMENT_COSTS[@]}")
    echo "[INFO] Zero cost: run Logistic only, reuse sample_frac policies during figure refresh."
fi

cost_checkpoint() {
    if [[ "$1" == zero_logistic ]]; then
        echo "zero_logistic.pkl"
    else
        echo "treatment_cost_${1/./p}.pkl"
    fi
}

echo "[INFO] parallel costs: $MAX_JOBS | tasks per cost: $ALGO_JOBS | per group: $GROUP_JOBS"

check_output_pkls() {
    local path="$1" candidate
    if [[ "$RESUME" == 1 && -f "$path" && -f "${path%.pkl}_stz.pkl" ]]; then
        return
    fi
    for candidate in "$path" "${path%.pkl}_stz.pkl"; do
        if [[ -e "$candidate" || -L "$candidate" ]]; then
            echo "[ERROR] Output PKL already exists: $candidate. Set RESUME=1 to continue." >&2
            exit 2
        fi
    done
}

# One directory and frozen set of zero-cost hyperparameters per sample size.
sample_fractions=()
output_dirs=()
for sample_pct in "${sample_pcts[@]}"; do
    if [[ "$sample_pct" == all && "$DATASET" == hillstrom ]]; then
        sample_frac=1.00
        sample_tag=all
    elif [[ "$sample_pct" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk -v p="$sample_pct" 'BEGIN {exit !(p > 0 && p <= 100)}'; then
        sample_frac=$(awk -v p="$sample_pct" 'BEGIN {printf (p == int(p) ? "%.2f" : "%.3f"), p / 100}')
        sample_frac="${SAMPLE_FRAC:-$sample_frac}"
        sample_tag="$sample_frac"
    else
        echo "[ERROR] Invalid sample percentage for $DATASET: $sample_pct" >&2
        exit 2
    fi
    sweep_dir="treatment_cost_with_fixed_${sample_tag}_sample_frac_${PILOT_FRAC}_pilot_frac"
    output_dir="$EXP_ROOT/$DATASET/$TARGET/$MU_MODEL_TYPE/$sweep_dir$suffix"
    mkdir -p -- "$output_dir"
    exec {sweep_lock}>"$output_dir/.treatment_cost.lock"
    if ! flock -n "$sweep_lock"; then
        echo "[ERROR] Duplicate or running sweep: $output_dir" >&2
        exit 2
    fi
    for cost in "${TREATMENT_COSTS[@]}"; do
        check_output_pkls "$output_dir/$(cost_checkpoint "$cost")"
    done
    echo "[INFO] output: $output_dir"
    output_dirs+=("$output_dir")
    sample_fractions+=("$sample_frac")
done

declare -A running=()
running_count=0
failed=0
wait_for_cost() {
    local pid status=0
    wait -n -p pid "${!running[@]}" 2>/dev/null || status=$?
    if [[ -z "${pid:-}" ]]; then
        # Collect a worker that Bash already marked as finished.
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

for index in "${!sample_pcts[@]}"; do
    output_dir="${output_dirs[$index]}"
    sample_args=(--sample_frac "${sample_fractions[$index]}")
    if [[ "${sample_pcts[$index]}" == all ]]; then
        sample_args+=(--full-cohort)
    fi
    for cost in "${TREATMENT_COSTS[@]}"; do
        outpath="$output_dir/$(cost_checkpoint "$cost")"
        algorithms=("${ALGORITHMS[@]}")
        if [[ "$cost" == zero_logistic ]]; then
            algorithms=(dast-logistic-action)
            cost=0
        fi
        run_args=("${common_args[@]}" "${sample_args[@]}" --algo_list "${algorithms[@]}" --treatment_cost "$cost" --outpath "$outpath")
        echo "[RUN ] treatment_cost=$cost -> $outpath"
        if (( MAX_JOBS == 1 )); then
            RUN_PARAMS_PER_CHECKPOINT=1 "$PYTHON_BIN" -u run_sims.py "${run_args[@]}"
            continue
        fi
        RUN_PARAMS_PER_CHECKPOINT=1 "$PYTHON_BIN" -u run_sims.py "${run_args[@]}" &
        running[$!]="$outpath"
        running_count=$((running_count + 1))
        if (( running_count >= MAX_JOBS )); then
            wait_for_cost
        fi
    done
done
while (( running_count > 0 )); do
    wait_for_cost
done
exit "$failed"
