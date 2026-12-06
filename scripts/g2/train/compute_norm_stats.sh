#!/usr/bin/env bash
# G2 归一化统计量计算入口（仅算 norm_stats.json，不启动训练、不解码视频）。
#
# 用法示例：
#   bash scripts/g2/train/compute_norm_stats.sh --config scripts/g2/configs/train/mixed2.yaml
#   bash scripts/g2/train/compute_norm_stats.sh --config scripts/g2/configs/train/umi.yaml --force-norm
#   bash scripts/g2/train/compute_norm_stats.sh --help
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
g2_openpi_run_train --norm-only "$@"
