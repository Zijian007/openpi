#!/usr/bin/env bash
# G2 Pi05 全参微调快捷入口（三模块全设为 full，其余参数透传给 train_pipeline.py）。
#
# 用法示例：
#   bash scripts/g2/train/train_full.sh --config scripts/g2/configs/train/mixed2.yaml --dry-run
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/g2/train/train_full.sh --fsdp-devices 2
#   bash scripts/g2/train/train_full.sh --help
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
g2_openpi_run_train --vision-mode full --language-mode full --action-expert-mode full "$@"
