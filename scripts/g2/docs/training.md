# G2 训练

[返回入口](../README.md) · [Policy 配置](policy.md) · [字段速查](../../../../g2-policy-protocol/docs/policy-config.md)

从仓库根目录运行。默认基座为 [`configs/train/default.yaml`](../configs/train/default.yaml)，本机路径与 GPU 可放在 gitignored 的 `configs/local.yaml`（参考 [`configs/local.example.yaml`](../configs/local.example.yaml)）。
新服务器先完成[环境安装与验证](environment.md)，包括协议包和本地项目安装。

## 最短路径

```bash
bash scripts/g2/bootstrap.sh --download-base
cp scripts/g2/configs/local.example.yaml scripts/g2/configs/local.yaml
# 编辑 local.yaml 填入本机 data.root / checkpoints.base_dir / runtime.gpus
.venv/bin/python scripts/g2/train/train_pipeline.py --config scripts/g2/configs/train/mixed2.yaml --dry-run
bash scripts/g2/train/train_smoke.sh --config scripts/g2/configs/train/mixed2.yaml
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml
```

每次实验放在 `runs/<experiment.name>/`，相对路径以仓库根目录为准：

```text
runs/<experiment.name>/
├── g2_train_config.yaml    # 实际配置；启动即写入，初始化成功后同步正式快照
├── train.log               # 本次启动配置和 norm/train 进程输出；续训追加
└── checkpoints/
    └── <step>/
        ├── params/
        ├── train_state/
        └── assets/         # 该 checkpoint 自带配置和统计量
```

启动就会创建实验目录；达到 `checkpoints.save_interval` 才出现权重步数目录。
在 tmux 等交互终端运行时保留动态进度条，并同步保存 `train.log`；非交互运行使用逐行日志。
共享统计量放在 `.cache/g2/norm/<签名>/`，签名包含数据、选臂、policy、相机和统计帧数。
`checkpoints.base_dir` 是实验根目录（默认 `./runs`）；`checkpoints.assets_dir` 是共享缓存根目录。
部署和续训使用 checkpoint 自带的统计量，不依赖共享缓存。
旧的 `checkpoints/` 和 `assets/` 兼容入口已清理；部署请使用 `runs/<实验名>/checkpoints/<步数>`。


## 数据

OpenPI 读 **LeRobot v2.1**。单源写 `data.path`（绝对路径直接生效，相对路径基于 `data.root` 解析），不是写死的文件夹名。需要 `meta/episodes_stats.jsonl`。

```bash
# 采数机导出 v2.1 后同步到训练机
rsync -avP .../recorded/vr/lerobot_v21/ ~/openpi/data/<相对 data.path>/
```

`HF_LEROBOT_HOME` 默认等于 YAML 的 `data.root`（见 `scripts/g2/_env.sh`）。导出列和段边界见[公共契约](../../../../g2-policy-protocol/README.md#职责划分)。

## 改配置

### 多数据集与预设目录

- **数据集预设**：放在 `scripts/g2/configs/dataset_preset/<name>.yaml`（如 `layer3_mixed.yaml`，完整字段见 `preset.example.yaml`），实验 YAML 只需写 `data: { preset: layer3_mixed }`，也可在同级覆写 `cameras` 或 `root`。也可直接内联单源 `data.path` 或多源 `data.sources`（支持纯路径字符串列表或 `{ path, weight }`）。
- **Policy 预设**：放在 `scripts/g2/configs/policy_preset/<name>.yaml`（`base_ase3_sabs`、`armbase_ase3_sabs`、`armbase_ase3_sse3_h2`、`base_ase3_sse3_h2`、`base_ase3_srot_h2`、`base_ase3_sgrip`、`base_ase3_snone`），实验 YAML 通过 `policy: { preset: <name> }` 引用并可在同级覆写局部字段（如 `action: { pose: { source: state } }`）。
- **Finetuning 预设**：放在 `scripts/g2/configs/finetuning_preset/<name>.yaml`（`all_full`、`vlm_lora_action_full`、`llm_lora_action_full`、`action_full`、`vision_full_llm_action_lora`、`all_lora`，完整字段见 `preset.example.yaml`），实验 YAML 支持字符串简写 `model.finetuning: vlm_lora_action_full`、自定义 `.yaml` 路径，或 `{ preset: vlm_lora_action_full, vision: { lora: { rank: 32 } } }` 局部覆写。
- **本机环境**：`configs/local.yaml`（gitignored）存放 `data.root`、`checkpoints.base_dir/assets_dir`、`runtime`、`training.num_workers` 与 `logging.wandb.project`。合并优先级：**`train/default.yaml` < `local.yaml` < 实验 YAML < CLI**；可用 `--no-local` 或 `G2_LOCAL_CONFIG=""` 临时跳过。

```bash
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --dry-run
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --smoke
```

多源 dry-run 读取本地元数据和文件信息，打印每个源的实际采样占比，不解码视频。全部不写 `weight`，或全部写 `weight: auto` 时自然混合；全部填写数字时按完整 episode 重复近似加权。`auto` 不能和数字权重混用。`data.image_size` 可省略，填写时 Pi05 仅接受 `[224, 224]`。

启动和 dry-run 的控制台仅显示各源的 episode 数、有效样本数、虚拟重复后的样本数、重复次数范围及实际占比；不展开 `resolved.mixture.lengths/plan` 的逐 episode 数字。完整列表仍保存在 checkpoint 的 `assets/g2_train_config.yaml` 中，供训练和续训恢复使用。

多源统计量写入 `.cache/g2/norm/<签名>/mix-<指纹>`，按展开分布计算，norm 阶段不解码视频。checkpoint 保存 asset_id，部署无需原始数据。续训校验混合身份，复用 checkpoint 统计量，但不保证数据顺序接续。

训练和部署代码与协议包一起更新。完整规则见[多数据集与图像尺寸](../../../../g2-policy-protocol/docs/policy-config.md#多数据集与图像尺寸)。

先改这几项就能跑：`experiment.name`、`experiment.arm`、`data.path`（或 `data.preset`）、`runtime.gpus`。
`policy` 默认已是 TeaPi：右臂实测绝对位姿，学习指令相对当前实测的分量差。改作差/坐标/历史见字段速查；自定义 YAML 只写要覆盖的叶子，其余继承 `configs/train.yaml`。字段翻译与 checkpoint 快照由 `openpi.adapters.g2.training_config` 维护。训练 YAML 没有格式版本号：未知字段一律拒绝；字段含义改变时换字段名。共享包只约束 `policy` 的状态、动作和时序语义。

| 字段 | 含义 |
|---|---|
| `training.batch_size` | 全局 batch，沿用 OpenPI 语义 |
| `training.steps` / `training.lr_schedule.peak_lr` | `num_train_steps` / 余弦调度器的 `peak_lr` |
| `training.num_workers` / `training.seed` | 数据加载进程数 / 随机种子 |
| `logging.log_interval` / `checkpoints.save_interval` | 日志 / checkpoint 保存间隔 |
| `checkpoints.resume` | 恢复当前实验最新完整 checkpoint |
| `finetuning.<模块>.mode` | `frozen` / `lora` / `full`，三个模块互不覆盖 |
| `training.smoke` | 短跑：batch=1、20 步、独立实验名、默认关 W&B |
| `policy.timing.action_horizon` | 预测帧数，默认 50，必须写在 YAML 里 |
| `model.discrete_state_input` | 状态是否编进 prompt；宽于 32 维必须 true |
| `model.type` | 模型适配器类型；PI05 的历史图像排布由适配器和 checkpoint 自动选择，不作为训练参数暴露 |
| `normalization.mode` | 新训练 `auto` / `force` / `skip`；续训读 checkpoint |
| `checkpoints.overwrite` | `true` 会删掉同名实验的全部权重 |
| `runtime.gpus` | 写入 `CUDA_VISIBLE_DEVICES`；已有环境变量优先 |

```bash
# 只覆盖部分字段的实验 YAML
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/my_experiment.yaml
bash scripts/g2/train/train_pipeline.sh --config scripts/g2/configs/my_experiment.yaml --batch-size 2
```

合并顺序：`configs/train/default.yaml` → `configs/local.yaml` → 实验 YAML → CLI。`--` 之后只接受 optimizer/EMA，例如 `-- --optimizer.clip-gradient-norm=0.5`。

### 自动实验名称

`experiment.name: auto` 按 `{date}_{dataset}_{arm}_{model}_{finetuning}_{policy}_bs{batch}_{steps}_{version}` 生成名称（按天排在最前，直接复用三套 preset 名）。
也可以自定义模板，自由组合以下占位符：

```yaml
experiment:
  name: "{date}_{dataset}_{arm}_{finetuning}_{version}"
  arm: right
```

例如 `20261210_layer3_mixed_both_pi05_all_full_armbase_ase3_sse3_h2_bs64_20k_v01`。
可用占位符：`{date}`（Asia/Taipei `YYYYMMDD`）、`{dataset}`（`dataset_preset` 名或数据目录名 / `mix<N>`）、`{task}`（配置文件名）、`{arm}`、`{model}`、`{finetuning}`（`finetuning_preset` 名或实际模块模式）、`{policy}`（`policy_preset` 名或 `{state}_{action}_h{history}`）、`{state}`、`{action}`、`{history}`、`{batch}`、`{steps}`、`{lr}`、`{version}`（当天同模板自 `v01` 起递增）。

版本号按同一实验根目录、同一模板和同一天已有名称的最大版本递增。
`--dry-run` 仅预览，不创建或预留目录；并发启动同一模板时应通过 `--exp-name` 指定不同名称。
生成后的完整名称会写入 checkpoint 快照和训练日志；续训直接用 `--resume-from runs/<生成的目录名>`：

```bash
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml --dry-run
# 续训示例：名称替换为实际生成的目录名
bash scripts/g2/train/train_pipeline.sh --resume-from runs/20261210_layer3_mixed_both_pi05_all_full_armbase_ase3_sse3_h2_bs64_20k_v01
```

手写的固定名称保持原样。短跑仍使用独立的时间戳名称，CLI 的 `--exp-name` 可覆盖。

## 预览、短跑、正式训练

```bash
# 打印生效配置；不读数据集、不训练。续训时会读 checkpoint 元数据
.venv/bin/python scripts/g2/train/train_pipeline.py --dry-run

bash scripts/g2/train/train_smoke.sh scripts/g2/configs/train/mixed2.yaml
bash scripts/g2/train/train_pipeline.sh scripts/g2/configs/train/mixed2.yaml
```

`train_pipeline.sh` 按 YAML 训练（全参微调在 YAML 设 `model.finetuning: all_full`）；`train_smoke.sh` 打开短跑；`compute_norm_stats.sh` 只算统计量。三个入口都支持在脚本内直接赋值 `G2_TRAIN_CONFIG="..."`，也支持首个位置参数或 `--config PATH` 指定 YAML。新实验默认不覆盖已有目录。

启用 W&B 在线记录时，入口在计算 norm stats、创建 checkpoint 目录和加载模型前，先用只读账号查询检查服务连接与登录，整个检查最多等待 20 秒，不创建测试 run。失败立即退出，提示检查当前终端（尤其 tmux）的代理变量和 W&B 登录；通过后才继续。`--dry-run`、`--norm-only`、关闭 W&B 或使用离线模式时跳过联网检查。

## 续训与基于旧权重继续微调

所有训练入口统一为 3 种模式：

| 目的 | 命令 | 说明 |
| --- | --- | --- |
| 新建训练 | `bash scripts/g2/train/train_pipeline.sh <YAML>` | 使用默认预训练权重开新实验，自动算/复用统计量 |
| 断点续训 / 训完加步数 | `bash scripts/g2/train/train_pipeline.sh --resume-from <run_dir> [--steps N]` | 同实验、同数据、同统计量，从最新完整 checkpoint 恢复优化器与步数继续训 |
| 换数据集 / 改权重继续微调 | `bash scripts/g2/train/train_pipeline.sh <新YAML> --init-from <旧run或ckpt路径>` | 开新实验，加载旧模型参数初始化，重算新数据 `norm_stats.json` 并重置优化器与学习率调度 |

### 断点续训 / 增加总步数（`--resume-from`）

```bash
bash scripts/g2/train/train_pipeline.sh --resume-from runs/Chapai_layer3_right --steps 100000 --dry-run
bash scripts/g2/train/train_pipeline.sh --resume-from runs/Chapai_layer3_right --steps 100000
```

- `--resume-from` 自动选择最新完整 checkpoint，并读取该 step 的 `assets/g2_train_config.yaml` 和统计量，无需填写 YAML；**不可与 `--config` 或 `--init-from` 混用**。
- `--steps` 是目标总步数（不是再加多少步），必须大于已保存步数。
- 必须找到完整 checkpoint，不会偷偷改成从头训练。可改总步数、worker、日志/保存间隔、GPU、FSDP；不可改模型、LoRA、policy、数据、batch、seed、学习率。`decay_steps: null` 时按保存时的周期恢复，拉长总步数不会自动拉长衰减。`--norm-only` 不能和续训一起用。

### 换数据集或改权重继续微调（`--init-from`）

断点续训（`--resume-from`）会严格校验数据集列表与权重，**不允许更换数据集或修改混合权重**。如果需要在已训好模型的基础上换数据集、增减数据源或调整混合权重继续微调，应开一个新实验，通过 `--init-from`（或在训练 YAML 中设置 `model.pretrained_path`）加载旧权重：

```bash
bash scripts/g2/train/train_pipeline.sh \
  <新数据集或新权重的训练YAML> \
  --init-from /hdd/zijianwang/openpi_runs/<旧实验名>
```

`--init-from` 支持直接传入 `<run_dir>`（自动选择最新完整 checkpoint 的 `params/`）、`<run_dir>/checkpoints/<步数>` 或具体 `params/` 目录（以及 `gs://...`）。该方式会加载旧模型的参数权重，并针对新数据集/新权重重新计算 `norm_stats.json`，同时从第 `0` 步重置优化器状态与学习率调度。

## 统计量

归一化和训练用同一份解析结果。`auto` 只在统计文件和配置签名都匹配时复用。数据变了路径没变，用 `--force-norm`。每份 checkpoint 的 `assets/g2_train_config.yaml` 保存实际生效配置；部署从这里恢复，不受后来改 YAML 的影响。

G2 统计阶段不解码视频，只读取所需的低维列。每个 worker、每个数据源最多缓存两个 4096 行数据块，
减少重叠动作窗口的重复读取；缓存不用于正式训练，也不写入 checkpoint。`scope: chunk` 的 SE(3) 编码
批量处理整段轨迹并复用各臂的参考逆矩阵。多源加权混合时，统计阶段对每个有效 episode 只遍历 1 遍并按混合计划的重复次数加权累加统计量，与全量遍历虚拟副本数学等价，避免重复计算。默认遍历全部唯一有效样本，保留混合比例、插值、历史和边界规则。
`training.num_workers` 同样控制统计阶段的 worker 数；`normalization.max_frames` 可限制统计样本窗口数，
但会将全量统计改成抽样估计，不限制正式训练数据量。

## 微调

### 与 LeRobot 对齐的 PI05 输入

新 PI05 训练固定使用公共 flat-history 输入约定，使用公共实现按时间拼接状态、横向拼接历史图像，
并将各相机的拼图 letterbox 成 224×224。两帧双臂 pose/rot6d 状态为 40 维，动作的有效维度为 20，
模型内部补到 32 维。配对的 LeRobot 配置是 `lerobot-finetune/scripts/g2/configs/train/pi05/mixed2.yaml`。
两边共用 G2 统计实现，均统计包含重复末尾目标的完整 chunk；归一化、状态 token 和动作补齐约定对应一致。
JAX/PyTorch 权重格式、随机数、图像增强及数值算子仍由各自后端实现，不保证训练轨迹或最终权重逐位一致。

旧 checkpoint 的布局从 checkpoint 快照恢复；没有布局记录的旧 checkpoint 使用 `legacy`，保留旧图像处理。
新训练不需要选择布局；恢复旧实验时也不需要把内部布局复制到 YAML。

默认 vision/language LoRA、动作专家全参。至少一个模块必须可训练。

```yaml
finetuning:
  vision: {mode: lora, lora: {rank: 16, alpha: 16.0, targets: [attention], rslora: false}}
  language: {mode: lora, lora: {rank: 16, alpha: 16.0, targets: [attention, ffn], rslora: false}}
  action_expert: {mode: full}
```

视觉 LoRA 只支持 `attention`；语言和动作专家可选 `attention` / `ffn`。`rslora: true` 时缩放为 alpha/sqrt(rank)。语言或动作专家用 LoRA 时关闭 EMA。改 LoRA 结构要换 `experiment.name`，不能拿旧优化器续训。当前默认会存到 `runs/<name>/checkpoints/`。

模型配置名仍用于说明模型与微调模式，但不再参与目录层级。实验目录只使用 `experiment.name`，完整模型、数据和 policy 信息保存在配置快照中。

## 单臂

```bash
.venv/bin/python scripts/g2/train/train_pipeline.py --arm right --exp-name right_arm_run
```

换臂会换配置名，必须重算统计量；原始双臂数据不用重导。缺的腕部相机填黑图并 mask。部署的 `--policy.dir` 必须指向这次实验的 step，不要复用双臂路径。服务端用双臂实测 EE 把单臂预测补回 20 维；域控按握手的 `arm` 只采对应相机、只向该侧发令。

## 常见问题

- `runs/<experiment.name>` 已存在且未开 overwrite：换 `experiment.name`，或通过 `--resume-from <run_dir>` 续训。
- 改了 delta/method/坐标/历史：新建实验并重算统计量。
- 自定义 YAML 在默认 `action.pose` 上只写 `delta: {enabled: false}`：会清掉继承的 `mode`、`reference` 和 `scope`。
- 宽状态却没开 `discrete_state_input`：配置阶段直接失败。


## YAML 归属与 checkpoint

训练 YAML 按职责组织字段：

| 分组 | 内容 |
| --- | --- |
| `experiment` | 实验名和选臂 |
| `runtime` | `gpus`、`fsdp_devices`、`mem_fraction` |
| `model` / `finetuning` | 基础模型、状态输入方式和各模块微调策略 |
| `data` / `policy` | 数据来源，以及状态、动作和时序约定 |
| `training` | 全局 batch、总步数、worker、seed、smoke、`lr_schedule` |
| `checkpoints` | 路径、resume、overwrite、保存频率与保留周期 |
| `normalization` | 统计量复用和采样上限 |
| `logging` | 指标打印间隔和 `wandb` |

`model.type` 当前仅接受 `pi05`，`model.pretrained_path` 映射到参数加载路径。
`resolved.mixture` 是混合数据规划器生成的快照元数据，实验 YAML 不需要手填。
冻结和全参模块可省略 `lora`；缺省选项在默认值继承后补全，保存快照时包含完整参数。

`logging.wandb.mode` 为 `auto` / `on` / `off`；`auto` 在 smoke 时关闭。
YAML 只将 true/false 作为布尔值，接受 `1e-5` 等科学计数法，并拒绝重复 key。
CLI `--steps`、`--batch-size`、`--num-workers`、`--log-interval`、`--save-interval`、
`--peak-lr`、`--decay-lr`、`--init-from` 优先于 YAML；完整参数见 `--help`。
`checkpoints.resume` 是布尔值，恢复当前实验的最新完整 checkpoint。
`CUDA_VISIBLE_DEVICES` 和 `XLA_PYTHON_CLIENT_MEM_FRACTION` 优先于 YAML 的对应设置。
可见设备数须能被 `runtime.fsdp_devices` 整除，全局 batch 须能被可见设备数整除。

`configs/train/default.yaml` 是默认基座，默认 GPU 为 0、实验名为 `g2_experiment`、关闭续训、自动复用统计量。
默认基座和实验 YAML 先各自翻译为内部配置，再合并显式覆盖。

新 checkpoint 的 `g2_train_config.yaml` 保存自包含配置；恢复时不合并当前训练模板。
早先的快照带有 `schema_version: 8`、`backend: openpi` 两个字段，读取时忽略；其他取值（如旧的 7）会被拒绝。

LeRobot 的 G2 训练 YAML 与本仓库段落对齐（batch_size 同为全局 batch）；两个框架的优化器与模型实现不同，同名参数不代表数值等价。
