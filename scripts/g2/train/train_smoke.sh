#!/usr/bin/env bash
# G2 Pi05 20 步短跑验证入口（batch=1、保留微调策略、默认关 W&B）。
#
# 用法示例：
#   bash scripts/g2/train/train_smoke.sh scripts/g2/configs/train/mixed2.yaml
#   bash scripts/g2/train/train_smoke.sh scripts/g2/configs/train/omnipicker_unload.yaml --dry-run
#   bash scripts/g2/train/train_smoke.sh --help
set -euo pipefail

# 可直接在此赋值默认 YAML（相对仓库根目录或绝对路径）；未赋值时默认使用 scripts/g2/configs/train/default.yaml。
# G2_TRAIN_CONFIG="scripts/g2/configs/train/mixed2.yaml"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
G2_TRAIN_MODE_FLAG="--smoke" g2_openpi_run_train "$@"
