#!/usr/bin/env bash
# G2 归一化统计量计算入口（仅算 norm_stats.json，不启动训练、不解码视频）。
#
# 用法示例：
#   bash scripts/g2/train/compute_norm_stats.sh scripts/g2/configs/train/mixed2.yaml
#   bash scripts/g2/train/compute_norm_stats.sh scripts/g2/configs/train/omnipicker_unload.yaml --force-norm
#   bash scripts/g2/train/compute_norm_stats.sh --help
set -euo pipefail

# 可直接在此赋值默认 YAML（相对仓库根目录或绝对路径）；未赋值时默认使用 scripts/g2/configs/train/default.yaml。
# G2_TRAIN_CONFIG="scripts/g2/configs/train/mixed2.yaml"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
G2_TRAIN_MODE_FLAG="--norm-only" g2_openpi_run_train "$@"
