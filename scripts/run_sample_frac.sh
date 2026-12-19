#!/usr/bin/env bash
set -euo pipefail

# Edit these settings to choose what to run. Sample sizes are percentages.
EXP_ROOT="${EXP_ROOT:-exp_nov_meta}"
DEFAULT_DATASET=criteo
CRITEO_SAMPLE_PCTS=(10 15)
HILLSTROM_SAMPLE_PCTS=(50 75 100)
MAX_JOBS="${MAX_JOBS:-1}"
TARGET="${TARGET:-conversion}"
MU_MODEL_TYPE="${MU_MODEL_TYPE:-mlp_clf}"
META_LEARNER_MU_MODEL_TYPE=mlp_clf
PILOT_FRAC="${PILOT_FRAC:-0.40}"
TREATMENT_COST="${TREATMENT_COST:-0}"
SEED_SEQUENCE="${SEED_SEQUENCE:-1088}"
N_SIM="${N_SIM:-50}"
N_FOLDS_DAMS="${N_FOLDS_DAMS:-5}"
MU_CROSSFIT_FOLDS="${MU_CROSSFIT_FOLDS:-}"
ALGORITHMS=(dast)
ACTION_METHOD=diff_in_means

seed_dir=""
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if (( $# > 0 )); then
    if (( $# != 2 )) || [[ "$1" != "--reuse-seeds-dir" || -z "${2:-}" ]]; then
        echo "Usage: bash scripts/run_sample_frac.sh [--reuse-seeds-dir DIR]" >&2
        exit 2
    fi
    seed_dir="$2"
    if [[ "$seed_dir" != /* && "$PWD" != "$repo_root" ]]; then
        seed_dir="$PWD/$seed_dir"
    fi
fi

cd "$repo_root"
case "/${seed_dir%/}/" in
    */hillstrom/conversion/*) seed_dataset=hillstrom ;;
    */criteo/conversion/*) seed_dataset=criteo ;;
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
    *) echo "[ERROR] Unsupported dataset: $DATASET" >&2; exit 2 ;;
esac
if [[ -n "${SAMPLE_PCT_START:-}${SAMPLE_PCT_STEP:-}${SAMPLE_PCT_END:-}" ]]; then
    last_index=$((${#sample_pcts[@]} - 1))
    sample_range=$(seq "${SAMPLE_PCT_START:-${sample_pcts[0]}}" \
        "${SAMPLE_PCT_STEP:-$default_step}" \
        "${SAMPLE_PCT_END:-${sample_pcts[$last_index]}}")
    sample_pcts=()
    while IFS= read -r sample_pct; do
        [[ -n "$sample_pct" ]] && sample_pcts+=("$sample_pct")
    done <<< "$sample_range"
fi
if (( ${#sample_pcts[@]} == 0 )); then
    echo "[ERROR] No sample percentages selected." >&2
    exit 2
fi
if [[ ! "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] MAX_JOBS must be a positive integer." >&2
    exit 2
fi
if (( MAX_JOBS > 1 && (BASH_VERSINFO[0] < 5 ||
    (BASH_VERSINFO[0] == 5 && BASH_VERSINFO[1] < 1)) )); then
    echo "[ERROR] Parallel runs require Bash 5.1 or newer." >&2
    exit 2
fi

sweep_dir="sample_frac_with_fixed_${PILOT_FRAC}_pilot_frac"
output_dir="${EXP_ROOT}/meta_mu_${META_LEARNER_MU_MODEL_TYPE}/${DATASET}/${TARGET}/${MU_MODEL_TYPE}"
if [[ -n "$MU_CROSSFIT_FOLDS" ]]; then
    if [[ ! "$MU_CROSSFIT_FOLDS" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
        echo '[ERROR] MU_CROSSFIT_FOLDS must be an integer >= 2.' >&2
        exit 2
    fi
    output_dir+="_mu_crossfit_${MU_CROSSFIT_FOLDS}"
fi
output_dir+="/$sweep_dir"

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
    --meta_learner_mu_model_type "$META_LEARNER_MU_MODEL_TYPE"
    --action_method "$ACTION_METHOD"
    --pilot_frac "$PILOT_FRAC"
    --treatment_cost "$TREATMENT_COST"
    --seed_sequence "$SEED_SEQUENCE"
    --N_sim "$N_SIM"
    --n_folds_dams "$N_FOLDS_DAMS"
    --algo_list "${ALGORITHMS[@]}"
)
if [[ -n "$MU_CROSSFIT_FOLDS" ]]; then
    common_args+=(--mu-crossfit-folds "$MU_CROSSFIT_FOLDS")
fi
if [[ "$DATASET" == criteo ]]; then
    criteo_source="${CRITEO_SOURCE:-local}"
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

mkdir -p "$output_dir"
echo "[INFO] $DATASET / $TARGET | ${ALGORITHMS[*]} | $MU_MODEL_TYPE | $ACTION_METHOD"
echo "[INFO] meta-learner mu: $META_LEARNER_MU_MODEL_TYPE"
echo "[INFO] sample percentages: ${sample_pcts[*]} ($N_SIM runs per size)"
echo "[INFO] max parallel jobs: $MAX_JOBS"
echo "[INFO] seeds: ${seed_dir:-sequence $SEED_SEQUENCE}"
echo "[INFO] output: $output_dir"

sample_fractions=()
checkpoints=()
seen_checkpoints=" "
for sample_pct in "${sample_pcts[@]}"; do
    # Examples: 50% → 0.50 and 050, 2.5% → 0.025 and 002.5.
    read -r sample_frac sample_tag < <(awk -v pct="$sample_pct" 'BEGIN {
        if (pct == int(pct)) printf "%.2f %03d\n", pct / 100, pct
        else                 printf "%.3f %05.1f\n", pct / 100, pct
    }')
    checkpoint="sample_frac_${sample_tag}.pkl"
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

sample_args() {
    local index="$1"
    local checkpoint="${checkpoints[$index]}"
    run_args=("${common_args[@]}" --sample_frac "${sample_fractions[$index]}")
    if [[ -n "$seed_dir" ]]; then
        run_args+=(--reuse_seeds_from "${seed_dir%/}/$checkpoint")
    fi
    run_args+=(--outpath "$output_dir/$checkpoint")
    echo "[RUN ] ${sample_pcts[$index]}% -> $checkpoint"
}

if (( MAX_JOBS == 1 )); then
    for index in "${!checkpoints[@]}"; do
        sample_args "$index"
        "$PYTHON_BIN" -u run_sims.py "${run_args[@]}"
    done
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
    running[$!]="${sample_pcts[$index]}% (${checkpoints[$index]})"
    running_count=$((running_count + 1))
    if (( running_count >= MAX_JOBS )); then
        wait_for_sample
    fi
done
while (( running_count > 0 )); do
    wait_for_sample
done
exit "$failed"
