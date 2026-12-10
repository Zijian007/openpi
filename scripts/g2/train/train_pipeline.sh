#!/usr/bin/env bash
# G2 Pi05 训练入口（先算/复用统计量，再训练；薄胶水透传给 train_pipeline.py）。
#
# 用法示例：
#   bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --dry-run
#   bash scripts/g2/train/train_pipeline.sh --config scripts/g2/configs/train/umi.yaml
#   bash scripts/g2/train/train_pipeline.sh --run runs/<实验名> --steps 60000
#   bash scripts/g2/train/train_pipeline.sh --help
#
# 常用环境变量：CUDA_VISIBLE_DEVICES、G2_LOCAL_CONFIG（设为空串可跳过 local.yaml）
set -euo pipefail

# 默认训练 YAML（相对仓库根目录）；传第一个位置参数或 --config PATH 可覆盖。
G2_TRAIN_CONFIG="/home/zijianwang/openpi/scripts/g2/configs/train/umi_shuirongC.yaml"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
if [[ $# -gt 0 && "$1" != -* ]]; then
  set -- --config "$1" "${@:2}"
fi
g2_openpi_run_train "$@"
