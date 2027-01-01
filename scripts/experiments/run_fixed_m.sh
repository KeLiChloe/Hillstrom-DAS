#!/usr/bin/env bash
set -euo pipefail

# 固定 M 实验。可直接修改下面的默认值，或在命令行覆盖。
# DATASET=criteo JOBS=8 N_SIM=5 bash scripts/experiments/run_fixed_m.sh

# 数据与输出
export DATASET="${DATASET:-hillstrom}"   # hillstrom 或 criteo
export EXP_ROOT="${EXP_ROOT:-exp_jan_scale}"
# 输出目录为 $EXP_ROOT/ablation/fixed_M/$DATASET/

# μ 模型。留空使用全部 8 个，指定多个时用空格分隔，例如 "linear logistic"。
# lightgbm_reg lightgbm_clf xgboost_reg xgboost_clf linear logistic mlp_reg mlp_clf
export MU_MODEL_TYPES="${MU_MODEL_TYPES-${MU_MODEL_TYPE:-}}"

# 并行与续跑
N_SIM="${N_SIM:-}"          # 留空使用所选 μ 共有的全部 seed，也可填写正整数
export JOBS="${JOBS:-4}"    # 同时计算的 seed 数
export RESUME="${RESUME:-1}" # 1 复用已完成的 seed，0 重新计算所选 seed

# 以下为固定实验设计，由 Python 实现。
# conversion，Hillstrom 100% 或 Criteo 10%，Pilot 50%，零成本
# M = 1 到 8，比较 DAS、MST、KMeans、GMM、CLR，统一用 DiM 选动作、AIPW 评估

if [[ -n "$N_SIM" ]]; then
    export N_SIM
else
    unset N_SIM
fi

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
exec "${PYTHON:-python3}" scripts/experiments/run_fixed_m.py "$@"
