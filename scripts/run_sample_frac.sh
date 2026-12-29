#!/usr/bin/env bash
set -euo pipefail

# Percentages use the experiment pool (Hillstrom 51,200, Criteo 1,258,164, Lazada 145,336).
EXP_ROOT="${EXP_ROOT:-exp_dec_final}"
DEFAULT_DATASET=criteo  # hillstrom, criteo or lazada
DEFAULT_TARGET=conversion  # conversion or visit. Lazada defaults to response.
CRITEO_SAMPLE_PCTS=(5 10 15 20)
HILLSTROM_SAMPLE_PCTS=(50 75 100 all)  # all includes the 12,800 tuning rows
LAZADA_SAMPLE_PCTS=(25 50 75 100)
MU_MODEL_TYPE="${MU_MODEL_TYPE:-lightgbm_clf}" # e.g. lightgbm_reg, xgboost, logistic
N_SIM="${N_SIM:-50}"
MAX_JOBS="${MAX_JOBS:-4}"      # Sample sizes in parallel.
ALGO_JOBS="${ALGO_JOBS:-10}"    # Total concurrent tasks per sample size.
GROUP_JOBS="${GROUP_JOBS:-5}"    # Concurrent seeds per algorithm group.
R_GROUP_JOBS="${R_GROUP_JOBS:-4}" # Additional cap per PolicyTree / Causal Forest group.
RESUME="${RESUME:-0}"           # Set to 1 to continue matching checkpoints.
PILOT_FRAC="${PILOT_FRAC:-0.40}"
SEED_SEQUENCE="${SEED_SEQUENCE:-1088}"
N_FOLDS_DAMS="${N_FOLDS_DAMS:-5}"
MU_CROSSFIT_FOLDS="${MU_CROSSFIT_FOLDS:-}"
ALGORITHMS=(
    # DAS variants run separately. MST and MST-DAMS also run in separate groups.
    dast-logistic-action
    dast-dim-action
    dast-dr-action
    
    # mst-dams
    mst

    kmeans
    # kmeans-dams

    gmm
    # gmm-dams

    clr
    # clr-dams

    policytree

    causal_forest_1000
    # One shared group for the meta-learners and uniform benchmarks.
    t_learner
    s_learner
    x_learner
    dr_learner
    uniform
)
seed_dir=""
comparison=false
report_only=false
split_tie_break=""
gmm_covariance_arg=()
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
while (( $# > 0 )); do
    case "$1" in
        --dast-comparison|--dast-report)
            comparison=true
            if [[ "$1" == --dast-report ]]; then report_only=true; fi
            shift
            continue
            ;;
        --split-tie-break)
            case "${2:-}" in
                original|wss|mixed) split_tie_break="$2" ;;
                *) echo '[ERROR] --split-tie-break requires original, wss or mixed.' >&2; exit 2 ;;
            esac
            ;;
        --reuse-seeds-dir)
            if [[ -z "${2:-}" || "$2" == --* || -n "$seed_dir" ]]; then
                echo '[ERROR] --reuse-seeds-dir requires one directory.' >&2
                exit 2
            fi
            seed_dir="$2"
            ;;
        --gmm-covariance-type)
            if [[ "${2:-}" != full && "${2:-}" != diag ]]; then
                echo '[ERROR] --gmm-covariance-type requires full or diag.' >&2
                exit 2
            fi
            gmm_covariance_arg=(--gmm-covariance-type "$2")
            ;;
        *)
            echo "Usage: bash scripts/run_sample_frac.sh [--reuse-seeds-dir DIR] [--gmm-covariance-type full|diag] [--split-tie-break original|wss|mixed]" >&2
            exit 2
            ;;
    esac
    shift 2
done
if [[ -n "$seed_dir" && "$seed_dir" != /* && "$PWD" != "$repo_root" ]]; then
    seed_dir="$PWD/$seed_dir"
fi

cd "$repo_root"
case "/${seed_dir%/}/" in
    */hillstrom/conversion/*) seed_dataset=hillstrom ;;
    */criteo/conversion/*) seed_dataset=criteo ;;
    */lazada/response/*) seed_dataset=lazada ;;
    *) seed_dataset="" ;;
esac
DATASET="${DATASET:-${seed_dataset:-$DEFAULT_DATASET}}"
if [[ -n "$seed_dataset" && "$DATASET" != "$seed_dataset" ]]; then
    echo "[ERROR] DATASET=$DATASET does not match the seed directory ($seed_dataset)." >&2
    exit 2
fi

case "$DATASET" in
    criteo) sample_pcts=("${CRITEO_SAMPLE_PCTS[@]}"); default_step=5 ;;
    hillstrom) sample_pcts=("${HILLSTROM_SAMPLE_PCTS[@]}"); default_step=25 ;;
    lazada) sample_pcts=("${LAZADA_SAMPLE_PCTS[@]}"); default_step=25; DEFAULT_TARGET=response ;;
    *) echo "[ERROR] Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
TARGET="${TARGET:-$DEFAULT_TARGET}"
if [[ "$DATASET" == lazada && "$TARGET" != response ]]; then
    echo "[ERROR] Lazada uses TARGET=response." >&2
    exit 2
fi
if [[ -n "${SAMPLE_PCT_START:-}${SAMPLE_PCT_STEP:-}${SAMPLE_PCT_END:-}" ]]; then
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
if [[ ! "$ALGO_JOBS" =~ ^[1-9][0-9]*$ || ! "$GROUP_JOBS" =~ ^[1-9][0-9]*$ ||
      ! "$R_GROUP_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] ALGO_JOBS, GROUP_JOBS and R_GROUP_JOBS must be positive integers." >&2
    exit 2
fi
if (( MAX_JOBS > 1 && (BASH_VERSINFO[0] < 5 ||
    (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1)) )); then
    echo "[ERROR] Parallel runs require Bash 5.1 or newer." >&2
    exit 2
fi

sweep_dir="sample_frac_with_fixed_${PILOT_FRAC}_pilot_frac"
output_dir="${EXP_ROOT}/${DATASET}/${TARGET}/${MU_MODEL_TYPE}"
if [[ -n "$MU_CROSSFIT_FOLDS" ]]; then
    if [[ ! "$MU_CROSSFIT_FOLDS" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
        echo '[ERROR] MU_CROSSFIT_FOLDS must be an integer >= 2.' >&2
        exit 2
    fi
    output_dir+="_mu_crossfit_${MU_CROSSFIT_FOLDS}"
fi
output_dir+="/$sweep_dir"
if $comparison; then
    ALGORITHMS=(dast-logistic-action dast-dim-action dast-dr-action)
    seed_dir="${seed_dir:-$output_dir}"
    split_tie_break="${split_tie_break:-wss}"
fi
split_tie_break="${split_tie_break:-original}"
if $comparison || [[ "$split_tie_break" != original ]]; then
    comparison_suffix="$split_tie_break"
    if [[ "$split_tie_break" == wss ]]; then
        comparison_suffix=wss_tol
    fi
    output_dir="${COMPARISON_ROOT:-${EXP_ROOT%/}_${comparison_suffix}}/${output_dir#"$EXP_ROOT"/}"
fi

if [[ -n "$seed_dir" && ! -d "$seed_dir" ]]; then
    echo "[ERROR] Seed directory not found: $seed_dir" >&2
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

common_args=(
    --dataset "$DATASET"
    --target "$TARGET"
    --mu_model_type "$MU_MODEL_TYPE"
    --pilot_frac "$PILOT_FRAC"
    --seed_sequence "$SEED_SEQUENCE"
    --N_sim "$N_SIM"
    --n_folds_dams "$N_FOLDS_DAMS"
    --algo-jobs "$ALGO_JOBS"
    --group-jobs "$GROUP_JOBS"
    --r-group-jobs "$R_GROUP_JOBS"
    "${gmm_covariance_arg[@]}"
    --split-tie-break "$split_tie_break"
    --algo_list "${ALGORITHMS[@]}"
)
if [[ -n "$MU_CROSSFIT_FOLDS" ]]; then
    common_args+=(--mu-crossfit-folds "$MU_CROSSFIT_FOLDS")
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

echo "[INFO] $DATASET / $TARGET | ${ALGORITHMS[*]} | $MU_MODEL_TYPE"
echo "[INFO] sample percentages: ${sample_pcts[*]} ($N_SIM runs per size)"
echo "[INFO] parallel sample sizes: $MAX_JOBS | tasks per size: $ALGO_JOBS | per group: $GROUP_JOBS | R group cap: $R_GROUP_JOBS"
echo "[INFO] seeds: ${seed_dir:-sequence $SEED_SEQUENCE}"
echo "[INFO] output: $output_dir"
echo "[INFO] DAST split tie-break: $split_tie_break"

sample_fractions=()
checkpoints=()
seen_checkpoints=" "
check_output_pkls() {
    local path="$output_dir/$1"
    if [[ "$RESUME" == 1 && -f "$path" && -f "${path%.pkl}_stz.pkl" ]]; then
        return
    fi
    local candidate
    for candidate in "$path" "${path%.pkl}_stz.pkl"; do
        if [[ -e "$candidate" || -L "$candidate" ]]; then
            echo "[ERROR] Output PKL already exists: $candidate" >&2
            exit 2
        fi
    done
}
for sample_pct in "${sample_pcts[@]}"; do
    if [[ "$sample_pct" == all ]]; then
        if [[ "$DATASET" != hillstrom ]]; then
            echo "[ERROR] The all tier is only available for Hillstrom." >&2
            exit 2
        fi
        sample_frac=1.0
        sample_tag=all
    else
        # Examples: 50% → 0.50 and 050, 2.5% → 0.025 and 002.5.
        read -r sample_frac sample_tag < <(awk -v pct="$sample_pct" 'BEGIN {
            if (pct == int(pct)) printf "%.2f %03d\n", pct / 100, pct
            else                 printf "%.3f %05.1f\n", pct / 100, pct
        }')
    fi
    checkpoint="sample_frac_${sample_tag}.pkl"
    if ! $report_only; then check_output_pkls "$checkpoint"; fi
    if [[ "$seen_checkpoints" == *" $checkpoint "* ]]; then
        echo "[ERROR] Multiple sample percentages resolve to $checkpoint." >&2
        exit 2
    fi
    seen_checkpoints+="$checkpoint "
    sample_fractions+=("$sample_frac")
    checkpoints+=("$checkpoint")
    if [[ -n "$seed_dir" && ! -f "${seed_dir%/}/$checkpoint" ]]; then
        echo "[ERROR] Seed file not found: ${seed_dir%/}/$checkpoint" >&2
        exit 2
    fi
done

report_comparison() {
    "$PYTHON_BIN" -m scripts.compare_dast_splits --split-tie-break "$split_tie_break" "$seed_dir" "$output_dir" "${checkpoints[@]}"
}
if $report_only; then
    report_comparison
    exit 0
fi
mkdir -p -- "$output_dir" "$repo_root/logs/sample_frac_locks"
absolute_output_dir="$(cd "$output_dir" && pwd -P)"
# Hold a lock per destination PKL across this launch so different tiers can share a directory.
for checkpoint in "${checkpoints[@]}"; do
    lock_key=$(printf '%s' "$absolute_output_dir/$checkpoint" | sha256sum)
    exec {lock_fd}>>"$repo_root/logs/sample_frac_locks/${lock_key%% *}"
    if ! flock -n "$lock_fd"; then
        echo "[ERROR] Output PKL is in use: $output_dir/$checkpoint" >&2
        exit 2
    fi
    check_output_pkls "$checkpoint"
done

sample_args() {
    local index="$1"
    local checkpoint="${checkpoints[$index]}"
    run_args=("${common_args[@]}" --sample_frac "${sample_fractions[$index]}")
    if [[ -n "$seed_dir" ]]; then
        run_args+=(--reuse_seeds_from "${seed_dir%/}/$checkpoint")
    fi
    local label="${sample_pcts[$index]}%"
    local full_cohort=false
    if [[ "${sample_pcts[$index]}" == all ]]; then
        label=all
        full_cohort=true
        run_args+=(--full-cohort)
    fi
    local sample_size
    sample_size=$("$PYTHON_BIN" -c 'from cohort_split import cohort_size
import sys
print(cohort_size(sys.argv[1], float(sys.argv[2]), full_cohort=sys.argv[3] == "true"))' \
        "$DATASET" "${sample_fractions[$index]}" "$full_cohort")
    run_args+=(--outpath "$output_dir/$checkpoint")
    echo "[RUN ] $label (N=$sample_size) -> $output_dir/$checkpoint"
}

if (( MAX_JOBS == 1 )); then
    for index in "${!checkpoints[@]}"; do
        sample_args "$index"
        "$PYTHON_BIN" -u run_sims.py "${run_args[@]}"
    done
    if $comparison; then report_comparison; fi
    exit 0
fi

declare -A running=()
running_count=0
failed=0
wait_for_sample() {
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

for index in "${!checkpoints[@]}"; do
    sample_args "$index"
    RUN_PARAMS_PER_CHECKPOINT=1 "$PYTHON_BIN" -u run_sims.py "${run_args[@]}" &
    running[$!]="${checkpoints[$index]}"
    running_count=$((running_count + 1))
    if (( running_count >= MAX_JOBS )); then
        wait_for_sample
    fi
done
while (( running_count > 0 )); do
    wait_for_sample
done
if $comparison && (( failed == 0 )); then report_comparison; fi
exit "$failed"
