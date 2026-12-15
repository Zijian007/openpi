#!/usr/bin/env bash
# 从 G2 OpenPI 训练 checkpoint 导出干净、自包含、可离线跨机部署的推理包（格式：g2_openpi_deploy_v1）。
#
# 导出目录内容（自动剔除优化器 train_state/ 及 data.path、wandb、lr_schedule 等训练侧配置）：
#   <output_dir>/
#   ├── policy_manifest.yaml             # 纯推理配置（模型结构、arm、cameras、policy_contract）
#   ├── norm_stats.json                  # 归一化统计量（平铺在根目录）
#   ├── params/                          # 纯推理权重
#   └── tokenizer/
#       └── paligemma_tokenizer.model    # 离线 tokenizer（传 --no-tokenizer 可跳过）
#
# 常用用法：
#   # 1. 指定实验目录，自动选取最新完整 step，默认导出到 runs/<实验名>/exports/step_<step>
#   bash scripts/g2/deploy/export_checkpoint.sh \
#     --run /home/zijianwang/openpi/runs/20261210_g2_umi_shuirongC
#
#   # 2. 指定具体 step，并自定义导出路径（例如导出到空间充裕的 /mnt/sda）
#   bash scripts/g2/deploy/export_checkpoint.sh \
#     --checkpoint /home/zijianwang/openpi/runs/20261210_g2_umi_shuirongC/checkpoints/30000 \
#     --output /mnt/sda/zijianwang/exports/20261210_g2_umi_shuirongC_step30000
#
#   # 3. 覆盖已有导出目录
#   bash scripts/g2/deploy/export_checkpoint.sh \
#     --run /home/zijianwang/openpi/runs/20261210_g2_umi_shuirongC \
#     --output /mnt/sda/zijianwang/exports/20261210_g2_umi_shuirongC_step30000 \
#     --overwrite
#
#   # 4. 导出后自动复制到远程部署机（读取 scripts/g2/configs/deploy/remote.yaml，或用参数覆盖）
#   bash scripts/g2/deploy/export_checkpoint.sh --run runs/<实验名> --push
#   bash scripts/g2/deploy/export_checkpoint.sh --run runs/<实验名> \
#     --remote-user zijianwang --remote-host 192.168.1.10 --remote-path /home/zijianwang/openpi_exports
#
#   # 5. 不打包 tokenizer（目标机自行使用缓存/外网），或指定本地 tokenizer 文件
#   bash scripts/g2/deploy/export_checkpoint.sh --run runs/<实验名> --no-tokenizer
#   bash scripts/g2/deploy/export_checkpoint.sh --run runs/<实验名> --tokenizer-path ~/.cache/openpi/big_vision/paligemma_tokenizer.model
#
#   # 6. 查看完整参数说明
#   bash scripts/g2/deploy/export_checkpoint.sh --help
#
# 参数说明：
#   --run PATH             训练实验目录（自动选择 checkpoints/ 下最新已提交的完整 step；与 --checkpoint 二选一）
#   --checkpoint PATH      具体 checkpoint step 目录（如 runs/<实验名>/checkpoints/30000；与 --run 二选一）
#   --output PATH          导出目标目录（省略时默认为 <实验目录>/exports/step_<step>）
#   --overwrite            若目标目录已存在，先原子替换覆盖（默认存在时报错保护）
#   --no-tokenizer         不打包 paligemma_tokenizer.model（不能与 --tokenizer-path 同用）
#   --tokenizer-path PATH  显式指定本地 paligemma_tokenizer.model 文件路径
#   --push / --no-push     导出后是否推送到远程服务器（默认按 configs/deploy/remote.yaml 的 auto_push 决定）
#   --remote-config PATH   指定远程部署配置文件（默认为 scripts/g2/configs/deploy/remote.yaml）
#   --remote-user USER     远程服务器 SSH 用户名（覆写 remote.yaml）
#   --remote-host HOST     远程服务器域名或 IP（覆写 remote.yaml）
#   --remote-port PORT     远程服务器 SSH 端口（默认 22）
#   --remote-path PATH     远程服务器存放导出包的父目录（覆写 remote.yaml）
#
# 跨机部署方式（将导出目录整目录复制到目标 GPU 机后执行）：
#   CUDA_VISIBLE_DEVICES=0 bash scripts/g2/deploy/serve_policy.sh --policy.dir /path/to/<导出目录>
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_env.sh"
cd "${G2_OPENPI_PROJECT_ROOT}"
exec env -u VIRTUAL_ENV uv run --no-sync --extra g2 scripts/g2/deploy/export_checkpoint.py "$@"
