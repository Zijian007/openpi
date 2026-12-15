#!/usr/bin/env bash
# G2 Pi05 训练入口（先算/复用统计量，再训练；薄胶水透传给 train_pipeline.py）。
#
# 用法示例：
#   bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --dry-run
#   bash scripts/g2/train/train_pipeline.sh --config scripts/g2/configs/train/umi.yaml
#   bash scripts/g2/train/train_pipeline.sh --help
#
# 断点续训（二选一）：
#   1) 指定完整实验目录（推荐：自动读取该 run 保存的配置并开启续训，无需额外传 --resume；可叠加 --steps 延长总步数）
#      bash scripts/g2/train/train_pipeline.sh --run /hdd/zijianwang/openpi_runs/<实验名>
#      bash scripts/g2/train/train_pipeline.sh --run /hdd/zijianwang/openpi_runs/<实验名> --steps 60000
#   2) 配合当前 YAML + --exp-name（自动去 checkpoints.base_dir/<实验名> 下找最新 checkpoint）
#      bash scripts/g2/train/train_pipeline.sh --config scripts/g2/configs/train/omnipicker_unload.yaml --resume --exp-name <实验名>
#
# 常用环境变量：CUDA_VISIBLE_DEVICES、G2_LOCAL_CONFIG（设为空串可跳过 local.yaml）
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
# 默认训练 YAML（相对仓库根目录）；传第一个位置参数、--config PATH 或设置 G2_TRAIN_CONFIG 可覆盖。
: "${G2_TRAIN_CONFIG:=${G2_OPENPI_PROJECT_ROOT}/scripts/g2/configs/train/omnipicker_unload.yaml}"
if [[ $# -gt 0 && "$1" != -* ]]; then
  set -- --config "$1" "${@:2}"
fi
g2_openpi_run_train "$@"
