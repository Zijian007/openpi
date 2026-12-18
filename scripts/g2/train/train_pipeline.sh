#!/usr/bin/env bash
# G2 Pi05 训练入口（先算/复用统计量，再训练；透传给 train_pipeline.py）。
#
# 3 种训练模式：
#   1) 新建训练（直接改下方 G2_TRAIN_CONFIG，或命令行传 YAML 路径）：
#      bash scripts/g2/train/train_pipeline.sh
#      bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --dry-run
#   2) 断点续训 / 训完加步数（读取该实验最新 checkpoint 保存的配置与统计量，不读 G2_TRAIN_CONFIG）：
#      bash scripts/g2/train/train_pipeline.sh --resume-from /hdd/zijianwang/openpi_runs/<实验名>
#      bash scripts/g2/train/train_pipeline.sh --resume-from /hdd/zijianwang/openpi_runs/<实验名> --steps 60000
#   3) 换数据集 / 改权重继续微调（开新实验，加载旧权重并重算统计量；支持传 run 目录 / ckpt 步数目录 / params 目录）：
#      bash scripts/g2/train/train_pipeline.sh <新YAML> --init-from /hdd/zijianwang/openpi_runs/<旧实验名>
#
# 查看全部参数：bash scripts/g2/train/train_pipeline.sh --help
# 常用环境变量：CUDA_VISIBLE_DEVICES、G2_LOCAL_CONFIG（设为空串可跳过 local.yaml）
set -euo pipefail

# 默认训练 YAML（支持仓库相对路径或绝对路径；命令行传位置参数 YAML / --config / --resume-from 时自动覆盖或跳过）。
G2_TRAIN_CONFIG="scripts/g2/configs/train/omnipicker_unload.yaml"

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
g2_openpi_run_train "$@"
