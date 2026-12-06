#!/usr/bin/env bash
# G2 Pi05 20 步短跑验证入口（batch=1、保留微调策略、默认关 W&B）。
#
# 用法示例：
#   bash scripts/g2/train/train_smoke.sh --config scripts/g2/configs/train/mixed2.yaml
#   bash scripts/g2/train/train_smoke.sh --config scripts/g2/configs/train/umi.yaml --dry-run
#   bash scripts/g2/train/train_smoke.sh --help
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
g2_openpi_run_train --smoke "$@"
