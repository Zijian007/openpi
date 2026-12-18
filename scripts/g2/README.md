# G2 × OpenPI π₀.₅

G2 的 LeRobot v2.1 数据训练和 WebSocket 推理入口，使用 JAX/OpenPI。
策略适配代码位于 [`src/openpi/adapters/g2/`](../../src/openpi/adapters/g2/)；
这里集中放配置、启动脚本、使用文档及入口测试。

## 文件布局

```text
scripts/g2/
├── README.md                  # 导航与快速开始
├── bootstrap.sh               # 安装依赖，可选下载基础权重
├── _env.sh                    # 共享路径、缓存和启动函数
├── configs/                   # 统一按职责分目录管理
│   ├── local.example.yaml     # 本机路径与 GPU 模板（复制为 local.yaml，gitignore）
│   ├── dataset_preset/        # 独立数据集预设（如 layer3_mixed.yaml）
│   ├── policy_preset/         # 独立 Policy 预设（如 armbase_ase3_sabs.yaml）
│   ├── finetuning_preset/     # 独立 Finetuning 预设（如 all_full.yaml、vlm_lora_action_full.yaml）
│   ├── train/                 # 训练基座 default.yaml 与各实验精简配置
│   └── deploy/                # 部署配置（默认 g2_pi05.yaml）
├── train/                     # 统计量与训练入口
│   ├── train_pipeline.py      # 配置解析 → norm → train
│   ├── train_pipeline.sh      # 按 train.yaml 正常训练
│   ├── train_smoke.sh         # 20 步短跑
│   └── compute_norm_stats.sh  # 只计算统计量
├── deploy/                    # 推理服务与通信检查
│   ├── serve_policy.py
│   ├── serve_policy.sh
│   ├── smoke_infer_client.py
│   └── smoke_infer_client.sh
├── docs/
│   ├── environment.md         # 新服务器从零安装、验证和排错
│   ├── training.md            # 从改 YAML 到短跑、续训、选臂
│   ├── deployment.md          # 加载 checkpoint、预热和推理检查
│   ├── policy.md              # 状态、动作、坐标系、时间与协议
│   ├── rtc.md                 # RTC 前缀引导和客户端调度
│   └── architecture.md        # 适配层职责与原生 OpenPI 边界
└── tests/                     # 启动入口回归测试
```

所有命令从 OpenPI 仓库根目录运行；配置中的相对数据、权重和输出路径也以仓库根目录为基准。
数据放在 `data/`；每次实验放在 `runs/<experiment.name>/`；共享归一化缓存放在 `.cache/g2/norm/`，不放在脚本目录。

## 快速开始

新服务器先按[环境安装指南](docs/environment.md)准备驱动、uv、仓库和协议包，再执行以下步骤。

1. 安装：`bash scripts/g2/bootstrap.sh`；默认只装运行依赖，加 `--download-base` 可下载 `pi05_base`。
2. 准备 LeRobot **v2.1** 数据；首次在新机器上复制 [`configs/local.example.yaml`](configs/local.example.yaml) 为 `configs/local.yaml`（已 gitignore）填入本机数据根目录、runs 目录与默认 GPU。
3. 预览后短跑，再启动正式训练：

   ```bash
   .venv/bin/python scripts/g2/train/train_pipeline.py --dry-run
   bash scripts/g2/train/train_smoke.sh
   bash scripts/g2/train/train_pipeline.sh
   ```

4. 修改 [`configs/deploy/g2_pi05.yaml`](configs/deploy/g2_pi05.yaml) 的 checkpoint 和进程设置，启动服务：

   ```bash
   bash scripts/g2/deploy/serve_policy.sh
   ```

5. 另一个终端检查推理通信：

   ```bash
   bash scripts/g2/deploy/smoke_infer_client.sh
   ```

部署从 checkpoint 的 `assets/g2_train_config.yaml` 恢复训练语义。`policy` 字段见 [公共配置速查](../../../g2-policy-protocol/docs/policy-config.md)；本仓库怎么覆盖 YAML、微调模块和短跑见下表。
默认微调为 vision/language LoRA、动作专家全参；GPU/FSDP 集中在 `runtime`，微调策略通过 `model.finetuning`（预设见 `configs/finetuning_preset/`）选择，`training.smoke` 独立控制短跑。训练字段和配置版本由本仓库维护，详见 [训练说明](docs/training.md#yaml-归属与-checkpoint)；`policy` 的状态、动作和时序语义由共享包约束。

## 使用文档

| 要做什么 | 入口 |
|---|---|
| 用命令行上传到 Google Drive，在 Colab 微调和续训 | [Colab 训练教程](colab.md) |
| 新服务器配环境、验证安装、解决缺包 | [环境安装](docs/environment.md) |
| 准备数据、改训练参数、短跑、续训、选臂 | [训练说明](docs/training.md) |
| 选择权重、启动服务、检查推理 | [部署说明](docs/deployment.md) |
| 本仓库如何覆盖 policy、快照和与 LeRobot 互拷 | [Policy 配置](docs/policy.md) |
| 配置推理延迟补偿和轨迹衔接 | [RTC](docs/rtc.md) |
| 找实现位置、理解 G2 与原生代码的依赖 | [适配架构](docs/architecture.md) |

训练和部署 Shell 入口均支持 `--config PATH`。不传时分别使用脚本内 `G2_TRAIN_CONFIG`（默认 `configs/train/default.yaml`）、`configs/deploy/g2_pi05.yaml`。
也可直接修改训练脚本中的 `G2_TRAIN_CONFIG="..."`，保存后直接运行。
三个训练 Shell 入口（`train_pipeline.sh` / `train_smoke.sh` / `compute_norm_stats.sh`）均支持第一个位置参数直接指定训练 YAML；相对路径以仓库根目录为准。
续训使用 `--resume-from <run_dir>`，基于旧权重换数据微调使用 `<新YAML> --init-from <旧run或ckpt路径>`。
可将不同实验的 YAML 放在 `configs/train/` 下，部署配置放在 `configs/deploy/` 下，通过启动参数选择：

```bash
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --dry-run
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml
bash scripts/g2/train/train_pipeline.sh --resume-from runs/<实验名> --steps 60000
bash scripts/g2/train/compute_norm_stats.sh scripts/g2/configs/train/mixed2.yaml

bash scripts/g2/deploy/serve_policy.sh --config scripts/g2/configs/deploy/g2_pi05.yaml
bash scripts/g2/deploy/smoke_infer_client.sh --config scripts/g2/configs/deploy/g2_pi05.yaml
```

训练配置合并优先级：`configs/train/default.yaml` < `configs/local.yaml` < 实验 YAML < CLI；部署 YAML 需包含完整部署设置。
Shell 入口也支持 Python 入口的临时覆盖，例如 `--batch-size 2`、`--port 8002`。
所有相对配置路径均以仓库根目录为基准；其他目录下的 YAML 可传绝对路径。
部署保留 `--deploy-config` 别名；smoke 客户端从同一份部署 YAML 读取地址和端口，`--host` / `--port` 可覆盖。

## 开发

```bash
bash scripts/g2/bootstrap.sh --dev
.venv/bin/python -m pytest -q scripts/g2/tests src/openpi/adapters/g2/tests
```

`--dev` 额外安装测试、代码检查和 Notebook 工具；服务启动不会自动同步或补装依赖。
OpenCV 统一使用 `opencv-python-headless`，支持图像编解码，不包含桌面窗口功能。
ALOHA 仿真单独通过 `uv sync --extra g2 --extra aloha --no-dev` 安装，G2 默认不安装。

跨采数机、GPU 和域控的操作见 [训练手册](../../../g2_wzj_docs/ops/ml/openpi-pi05-train-g2.md)
和 [部署手册](../../../g2_wzj_docs/ops/ml/openpi-pi05-deploy-g2.md)。
OpenPI 与 lerobot-finetune 的数据和 checkpoint 不互通。
