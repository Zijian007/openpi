# 在 Google Colab 上微调 OpenPI G2

[G2 文档首页](README.md) · [环境安装](docs/environment.md) · [训练配置与续训](docs/training.md) · [部署说明](docs/deployment.md)

## 整体心智模型：本地 ⇄ GitHub / Hugging Face ⇄ Colab

```text
[Linux 服务器]  ──① 代码 push GitHub / 数据传 HF──▶  [GitHub + Hugging Face]
 (代码/数据大本营)                                       │              ▲
       ▲                                    ② git clone + hf download    │ ④ 训完一段打包上传 ckpt
       │                                                 ▼              │
       └───────⑤ hf download 拉回 ckpt ─────────────  [Google Colab (/content)]
               (用于本地推理 / 部署 / 续训)              (③ 装环境 → 短跑 → 训练 / 续训)
```

- **无需挂载 Google Drive 和配置 OAuth**：只需要 `HF_TOKEN`（私有代码仓再加 `GITHUB_TOKEN`），网页版 Colab 和 **VS Code Google Colab 插件**都能直接开箱运行。
- **Colab `/content` 是一次性临时盘**：跑完一段训练后，把实验目录打成 `.tar` 上传到 Hugging Face 私有 Model 仓库；断线或换卡时再拉回来继续训。
- **Token 安全**：不要把 `HF_TOKEN` / `GITHUB_TOKEN` 明文提交进 Git（网页版 Colab 可存左侧 Secrets；VS Code 插件直接用 `getpass` 交互输入）。

> 如果代码或数据受限于内网/合规要求、不能放到 GitHub / Hugging Face，文末 [附录](#附录备选方案google-drive--rclone) 保留了完整的 **Google Drive + `rclone`** 方案。

---

## 1. 准备检查：Token、路径约定与 GPU

### Token 准备

- **`HF_TOKEN`（必需）**：在 [Hugging Face Tokens](https://huggingface.co/settings/tokens) 生成一个 **Write** 权限的 token（私有 Dataset 和 Model 仓库免费）。
- **`GITHUB_TOKEN`（仅私有代码仓需要）**：在 [GitHub Tokens](https://github.com/settings/tokens) 生成带 `repo` 权限的 token（公开仓可留空）。

### 路径与仓库对照

本文以右臂 `Sing_TeaPi` 为例；**换自己的仓库、数据集或实验时，修改对应变量即可**：

| 维度 | Linux 服务器 | GitHub / Hugging Face | Google Colab (`/content/`) |
|---|---|---|---|
| **代码** | `~/openpi` 与 `~/g2-policy-protocol` | GitHub 仓库（`OPENPI_REPO`、`PROTOCOL_REPO`） | `/content/openpi` 与 `/content/g2-policy-protocol` |
| **数据** | `~/openpi/data/<REPO_ID>`（例：`vr/Sing_TeaPi/lerobot_v21`） | HF 私有 Dataset（`HF_DATASET`） | `/content/data/<REPO_ID>` |
| **Checkpoint** | `~/openpi/runs/<EXP_NAME>`（例：`colab_g2_lora`） | HF 私有 Model（`HF_CKPT_REPO`） | `/content/openpi/runs/<EXP_NAME>` |

### GPU 选择

| GPU 型号 | 显存 | 适用场景 |
|---|---|---|
| **A100** | 40 / 80 GB | 首次正式训练首选（单卡 `batch=1` 跑 LoRA） |
| **L4** | 24 GB | 接近仓库 LoRA 显存估算，适合短跑验证 |
| **T4** | 16 GB | 显存不足以训练，适合先验证拉取代码与环境安装 |

> 单卡显存估算：LoRA **> 22.5 GB**、全参微调 **> 70 GB**，实际 GPU 与运行时长以 Colab 分配为准。  
> 参考：[OpenPI 硬件要求](../../README.md#requirements) · [Google GPU 规格](https://cloud.google.com/compute/docs/gpus) · [Colab 资源限制](https://research.google.com/colaboratory/faq.html)

---

## 2. [Linux 服务器] 推送代码到 GitHub、数据到 Hugging Face

### 2.1 推送代码

确认 `~/openpi` 和 `~/g2-policy-protocol` 的最新修改都已经 `git push` 到 GitHub 目标分支。

### 2.2 上传数据集到 Hugging Face（数据已在 HF 可跳过）

```bash
cd ~/openpi
export HF_HOME=~/.cache/openpi-hf
export HF_TOKEN="hf_你的WriteToken"
.venv/bin/huggingface-cli upload-large-folder <你的HF用户名>/<数据集仓名> \
  ~/openpi/data/vr/Sing_TeaPi/lerobot_v21 --repo-type dataset --private
```

- `--private` 会在仓库不存在时自动创建私有 Dataset 仓库；`upload-large-folder` 支持断点续传、海量小文件和后续增量更新。
- 数据需为 G2 导出的 LeRobot v2.1（含 `meta/info.json`、`episodes_stats.jsonl`、Parquet 与视频，详见 [G2 数据说明](docs/training.md#数据)）。

---

## 3. [Google Colab] 拉代码、装环境并下载数据

新建 Colab Notebook（或在 VS Code 用 **Google Colab 插件**打开本地 `.ipynb`，右上角选 Colab GPU Kernel）；先确认运行时已选 **NVIDIA GPU**。以下每个代码块单独放一个单元，按 **Shift + Enter** 运行。

**第 1 个单元（Python）：统一配置变量与安全输入 Token**

```python
import os
from getpass import getpass

# === 换仓库、数据或实验时只需改这里，后续 %%bash 单元自动生效 ===
os.environ['OPENPI_REPO'] = 'github.com/<org>/openpi.git'
os.environ['PROTOCOL_REPO'] = 'github.com/<org>/g2-policy-protocol.git'
os.environ['HF_DATASET'] = '<你的HF用户名>/<数据集仓名>'
os.environ['HF_CKPT_REPO'] = '<你的HF用户名>/<ckpt仓名>'
os.environ['REPO_ID'] = 'vr/Sing_TeaPi/lerobot_v21'
os.environ['EXP_NAME'] = 'colab_g2_lora'

# 不会明文保存在 Notebook 中（网页版 Colab 也可改用 google.colab.userdata 从 Secrets 读取）
os.environ['HF_TOKEN'] = getpass('HF_TOKEN: ')
os.environ['GITHUB_TOKEN'] = getpass('GITHUB_TOKEN (公开代码仓直接回车): ')
```

**第 2 个单元（`%%bash`）：拉取并排代码、安装 `.venv` 并验证 GPU**

```bash
%%bash
nvidia-smi
AUTH="${GITHUB_TOKEN:+${GITHUB_TOKEN}@}"
git clone "https://${AUTH}${OPENPI_REPO}" /content/openpi
git clone "https://${AUTH}${PROTOCOL_REPO}" /content/g2-policy-protocol

apt-get update -qq && apt-get install -y -qq git-lfs ffmpeg && pip install -q uv
cd /content/openpi && bash scripts/g2/bootstrap.sh --download-base
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda .venv/bin/python -c "import jax; print(jax.devices())"
```

- **检查点**：输出中看到 `CudaDevice` 后即可继续（只想浏览代码到此结束）。训练命令自动调用 `/content/openpi/.venv/bin/python`，Notebook 内核无需切换。详见 [G2 环境说明](docs/environment.md)。

**第 3 个单元（`%%bash`）：从 Hugging Face 下载 LeRobot 数据集**

```bash
%%bash
cd /content/openpi
.venv/bin/huggingface-cli download "$HF_DATASET" --repo-type dataset \
  --local-dir "/content/data/$REPO_ID"
```

- 数据会直接落盘到 `/content/data/$REPO_ID` 本地盘，避免网络 I/O 瓶颈；之后代码有更新只需在 `/content/openpi` 下 `git pull` 即可。

---

## 4. [Google Colab] 20 步短跑验证

显式传入 [`configs/train.yaml`](configs/train.yaml) 并覆盖为 Colab 数据路径，三模块全设为 LoRA、单卡 `batch=1`、关闭 W&B：

```bash
%%bash
cd /content/openpi
CUDA_VISIBLE_DEVICES=0 bash scripts/g2/train/train_smoke.sh \
  --config scripts/g2/configs/train.yaml \
  --data-root /content/data --data-path "$DATA_PATH" \
  --vision-mode lora --language-mode lora --action-expert-mode lora \
  --num-workers 2 --log-interval 1 --no-wandb
```

- 想先只检查配置解析而不启动训练，在命令末尾加上 `--dry-run`。
- **检查点**：看到 `Step 20` 和 `Done:` 表示整条链路验证通过（输出位于 `/content/openpi/runs/g2_vr_smoke_*/`，含 `train.log`）。详见 [G2 短跑与正式训练](docs/training.md#预览短跑正式训练)。

> **改用多数据集 YAML 时**：在配置里填写 `data.root` 和各 `data.sources`，命令行去掉 `--data-root` 和 `--data-path`。参考 [多数据集和采样配置](docs/training.md#多数据集) · [G2 Policy 配置](docs/policy.md)。

---

## 5. [Google Colab] 分段训练、备份到 HF 与续训

> **重要**：Colab `/content` 随运行时释放而清空。把单次 `--steps` 控制在当前运行时可完成的范围内，跑完一段立即备份；**首次训练就定好最终的 `--decay-steps`**（续训会延续该学习率调度）。

### 5.1 开始正式训练

```bash
%%bash
cd /content/openpi
CUDA_VISIBLE_DEVICES=0 bash scripts/g2/train/train_pipeline.sh \
  --config scripts/g2/configs/train.yaml \
  --exp-name "$EXP_NAME" --checkpoint-base-dir /content/openpi/runs \
  --data-root /content/data --data-path "$DATA_PATH" \
  --vision-mode lora --language-mode lora --action-expert-mode lora \
  --batch-size 1 --num-workers 2 --no-wandb \
  --steps 500 --warmup-steps 100 --decay-steps 2000 \
  --log-interval 10 --save-interval 100 --keep-period none
```

- `--save-interval 100` 每 100 步保存（结束时保存最后一步），`--keep-period none` 只留最新 checkpoint 节省本地空间。
- 开新实验请在第 3 节修改 `EXP_NAME`。详见 [G2 checkpoint 保存规则](docs/training.md#yaml-归属与-checkpoint)。

### 5.2 把 ckpt 备份到 Hugging Face 私有仓库

把整个实验目录打成一个不压缩的 `.tar` 再上传，既快又能避开 JAX/Orbax 大量分片文件的提交限制，带时间戳也不会覆盖历史存档：

```bash
%%bash
cd /content/openpi
ARCHIVE="${EXP_NAME}-$(date +%m%d-%H%M).tar"
tar -cf "/content/$ARCHIVE" -C /content/openpi/runs "$EXP_NAME"
.venv/bin/huggingface-cli upload "$HF_CKPT_REPO" "/content/$ARCHIVE" "$ARCHIVE" \
  --repo-type model --private
```

- **检查点**：终端打印出上传成功的仓库文件链接后，即可放心关闭运行时。

### 5.3 断线或换卡后恢复并续训

新运行时先重跑 **第 3 节** 恢复代码、环境与数据（在 HF 仓库页面查看要恢复的 `<归档文件名>.tar`；若原运行时目录还在，跳过下载解压直接跑续训命令）：

```bash
%%bash
cd /content/openpi
mkdir -p /content/openpi/runs
.venv/bin/huggingface-cli download "$HF_CKPT_REPO" "<归档文件名>.tar" \
  --repo-type model --local-dir /content
tar -xf "/content/<归档文件名>.tar" -C /content/openpi/runs
CUDA_VISIBLE_DEVICES=0 bash scripts/g2/train/train_pipeline.sh \
  --resume-from "/content/openpi/runs/$EXP_NAME" --steps 2000 --no-wandb
```

- `--resume-from` 会自动恢复原配置和归一化统计量；`--steps 2000` 是**目标总步数**。跑完本段后记得再执行 **5.2** 备份。详见 [G2 续训说明](docs/training.md#断点续训--增加总步数--resume-from)。

---

## 6. [Linux 服务器] 把训练好的 ckpt 拉回本地

```bash
cd ~/openpi
export HF_HOME=~/.cache/openpi-hf
export HF_TOKEN="hf_你的Token"
mkdir -p ~/openpi/runs
.venv/bin/huggingface-cli download <你的HF用户名>/<ckpt仓名> "<归档文件名>.tar" \
  --repo-type model --local-dir ~/openpi/runs
tar -xf ~/openpi/runs/<归档文件名>.tar -C ~/openpi/runs
```

- **检查点**：确认 `~/openpi/runs/<EXP_NAME>/checkpoints/<步数>/` 下包含 `params/`、`train_state/` 与 `assets/g2_train_config.yaml`。
- **下一步**：目录结构与本地直接训练完全一致，可直接按 [部署说明](docs/deployment.md) 启动推理，或按 [训练配置与续训](docs/training.md#续训与基于旧权重继续微调) 继续本地训练。

---

## 7. 常见问题排查

| 现象 | 检查方法 |
|---|---|
| `git clone` 私有仓鉴权失败 | 确认 `GITHUB_TOKEN` 具备 `repo` 权限，且 `OPENPI_REPO` / `PROTOCOL_REPO` 不带 `https://` 前缀。 |
| `huggingface-cli` 报 `401` / `403` | 确认 `HF_TOKEN` 具有 **Write** 权限，且仓库名 `<用户名>/<仓名>` 拼写正确。 |
| 本地服务器报 `/opt/huggingface_cache` 无写权限 | 运行 `huggingface-cli` 前先 `export HF_HOME=~/.cache/openpi-hf`。 |
| Colab 报变量为空 | 重启运行时后环境变量会清空，重新运行第 3 节第 1 个 Python 单元即可。 |
| bootstrap 找不到 `g2-policy-protocol` | 检查 `/content/g2-policy-protocol/pyproject.toml`，确保协议包与 OpenPI 并排。 |
| 数据检查报找不到 `meta/info.json` | 确认 `/content/data/<REPO_ID>/meta/info.json` 存在，没有多套一层目录。 |
| `nvidia-smi` 或 JAX 找不到 CUDA | 确认 Notebook 连接 NVIDIA GPU，再用 `.venv/bin/python` 重跑第 3 节 GPU 检查。 |
| `RESOURCE_EXHAUSTED` / OOM | 检查实际显存与 `global batch: 1`，确认三模块都是 LoRA，仍报错需换更大显存 GPU。 |
| 保存时提示磁盘满 | `df -h /content` 检查 Colab 本地盘，可先删除旧的 `/content/*.tar` 再打包备份。 |
| 续训提示缺少完整 checkpoint | 确认 `runs/<EXP_NAME>/checkpoints/<步数>/` 下的 `params/`、`train_state/` 和 `assets/` 完整，并用 `--resume-from ... --dry-run` 预览。 |

---

## 附录：备选方案（Google Drive + rclone）

<details>
<summary>代码或数据不能上 GitHub / Hugging Face？展开查看 Google Drive + rclone 备选方案</summary>

### A. 本地打包并上传到 Google Drive

1. **打包代码与 LeRobot 数据**（LeRobot 含视频与 Parquet，直接 `tar -cf` 不压缩速度最快；小数据集也可跳过打包直接传目录）：

   ```bash
   # 1. 代码（含并排两仓库的当前 HEAD）
   rm -rf /tmp/openpi-pack && mkdir -p /tmp/openpi-pack
   git -C ~/openpi archive --prefix=openpi/ HEAD | tar -x -C /tmp/openpi-pack
   git -C ~/g2-policy-protocol archive --prefix=g2-policy-protocol/ HEAD | tar -x -C /tmp/openpi-pack
   tar -czf ~/openpi-colab-src.tar.gz -C /tmp/openpi-pack openpi g2-policy-protocol

   # 2. 数据（只打包不压缩）
   tar -cf ~/openpi-dataset.tar -C ~/openpi/data vr/Sing_TeaPi/lerobot_v21
   ```

2. **配置 `rclone`（一次性）**：若无 `sudo`，先把静态二进制装到 `~/.local/bin`（或 `conda install -c conda-forge rclone`）：

   ```bash
   mkdir -p ~/.local/bin
   curl -LO https://downloads.rclone.org/rclone-current-linux-amd64.zip
   unzip -j rclone-current-linux-amd64.zip '*/rclone' -d ~/.local/bin/
   chmod +x ~/.local/bin/rclone
   export PATH="$HOME/.local/bin:$PATH"
   ```

   - **创建 OAuth 凭据**：在 [Google Cloud Console](https://console.cloud.google.com/) 新建项目 → 启用 **Google Drive API** → **Google Auth Platform**（外部应用，并在 **受众群 → 测试用户** 添加自己的 Gmail；测试态 token 每 7 天需 `rclone config reconnect gdrive:` 续期，不想每周重登可点 **发布应用**）→ 创建 **桌面应用（Desktop app）** 客户端获取 `Client ID` 与 `Client Secret`。参考 [rclone 创建 Client ID](https://rclone.org/drive/#making-your-own-client_id)。
   - **配置远端**：运行 `rclone config` → `n` → name `gdrive` → Storage `drive` → 填入 `client_id` / `client_secret` → scope `drive` → `service_account_file` 回车 → 高级配置 `n` → `Use web browser...` 选 `y`（同时在 VS Code **PORTS** 面板转发 **`53682`**，或 `ssh -L 53682:127.0.0.1:53682 <user>@<host>`）→ 浏览器弹出 `Google hasn’t verified this app` 点 **Continue** 授权 → `Shared Drive` 选 `n`。参考 [rclone 远程授权](https://rclone.org/remote_setup/)。
   - **验证**：`rclone lsd gdrive:`（中断或过期时用 `rclone config reconnect gdrive:` 重连）。

3. **上传到 Drive**（或浏览器在「我的云端硬盘」建 `openpi-colab` 手动上传）：

   ```bash
   rclone copy --progress ~/openpi-colab-src.tar.gz gdrive:openpi-colab/
   rclone copy --progress ~/openpi-dataset.tar gdrive:openpi-colab/
   ```

### B. Colab 挂载 Drive、解压并装环境

参考 [Colab Drive 示例](https://colab.research.google.com/notebooks/io.ipynb)：

```python
import os
from google.colab import drive

drive.mount('/content/drive')
os.environ['DRIVE_DIR'] = '/content/drive/MyDrive/openpi-colab'
os.environ['REPO_ID'] = 'vr/Sing_TeaPi/lerobot_v21'
os.environ['EXP_NAME'] = 'colab_g2_lora'
```

```bash
%%bash
tar -xzf "$DRIVE_DIR/openpi-colab-src.tar.gz" -C /content
mkdir -p /content/data && tar -xf "$DRIVE_DIR/openpi-dataset.tar" -C /content/data
nvidia-smi
apt-get update -qq && apt-get install -y -qq git-lfs ffmpeg && pip install -q uv
cd /content/openpi && bash scripts/g2/bootstrap.sh --download-base
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda .venv/bin/python -c "import jax; print(jax.devices())"
```

接下来可直接按正文 **第 4 节** 和 **第 5.1 节** 执行短跑与训练。

### C. 备份到 Drive、续训与拉回本地

- **Colab 备份到 Drive**（先打 `.tar` 再 `.partial` 原子改名）：
  ```bash
  %%bash
  mkdir -p "$DRIVE_DIR/runs"
  ARCHIVE="${EXP_NAME}-$(date +%m%d-%H%M).tar"
  tar -cf "/content/$ARCHIVE" -C /content/openpi/runs "$EXP_NAME"
  cp "/content/$ARCHIVE" "$DRIVE_DIR/runs/$ARCHIVE.partial" \
    && mv "$DRIVE_DIR/runs/$ARCHIVE.partial" "$DRIVE_DIR/runs/$ARCHIVE"
  ```
- **Colab 恢复续训**：
  ```bash
  %%bash
  mkdir -p /content/openpi/runs
  tar -xf "$DRIVE_DIR/runs/<归档文件名>.tar" -C /content/openpi/runs
  cd /content/openpi
  CUDA_VISIBLE_DEVICES=0 bash scripts/g2/train/train_pipeline.sh \
    --resume-from "/content/openpi/runs/$EXP_NAME" --steps 2000 --no-wandb
  ```
- **Linux 服务器拉回**：
  ```bash
  rclone lsl gdrive:openpi-colab/runs
  mkdir -p ~/openpi/runs
  rclone copy --progress gdrive:openpi-colab/runs/<归档文件名>.tar ~/openpi/runs/
  tar -xf ~/openpi/runs/<归档文件名>.tar -C ~/openpi/runs
  ```

</details>
