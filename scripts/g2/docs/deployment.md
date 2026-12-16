# G2 部署

[返回入口](../README.md) · [通信与架构](architecture.md) · [RTC](rtc.md)

新服务器先完成[环境安装与验证](environment.md)；仅部署已有 checkpoint 不需要训练数据。

`configs/deploy/g2_pi05.yaml` 的 `checkpoint` 指向 `runs/<experiment.name>/checkpoints/<step>/`，选择权重和进程设置，`serve_policy.sh` 调用专属 `scripts/g2/deploy/serve_policy.py`，通过 G2 适配层加载模型。
原生 `scripts/serve_policy.py` 保持原生协议，不处理 G2 preset 或 G2 控制器。
`server.image_encoding` 选择域控发送相机图像的方式：`jpeg`（默认，体积小）或 `raw`；server 在握手中声明，域控照此编码。
默认 **warmup**：监听前进行两次普通推理；启用 RTC 时再进行两次引导推理，提前完成 JAX JIT；`--no-warmup` 可关。
`JAX_COMPILATION_CACHE_DIR` 在 `scripts/g2/_env.sh` 里指到 `$OPENPI_DATA_HOME/jax_compile_cache`。

多个推理配置可分别保存为 `configs/deploy/g2_pi05_right.yaml`、`configs/deploy/g2_pi05_left.yaml` 等完整 YAML，
使用 `--config PATH` 选择；原来的 `--deploy-config PATH` 仍兼容。
不传时读取 `configs/deploy/g2_pi05.yaml`。服务端与 smoke 客户端使用同一份文件：

```bash
bash scripts/g2/deploy/serve_policy.sh --config scripts/g2/configs/deploy/g2_pi05.yaml
# 另一个终端；自动读取该 YAML 的 host 和 port
bash scripts/g2/deploy/smoke_infer_client.sh --config scripts/g2/configs/deploy/g2_pi05.yaml
```

上述文件名为示例，需先创建。服务端 CLI（如 `--policy.dir`、`--port`）覆盖所选 YAML。
smoke 客户端将监听地址 `0.0.0.0` / `::` 换为本机回环地址；连接远程服务时可传 `--host GPU主机地址`。
相对配置路径以仓库根目录为基准，绝对路径也支持。

```bash
# configs/deploy/g2_pi05.yaml 默认 :8001；LeRobot 默认 :8002，可同时运行
CUDA_VISIBLE_DEVICES=0 bash scripts/g2/deploy/serve_policy.sh \
  --policy.dir runs/<experiment.name>/checkpoints/<step>
# 省略 --policy.dir 使用 configs/deploy/g2_pi05.yaml 的 checkpoint；训练语义和 arm 从快照恢复
# healthz 在 warmup 结束后才 OK；日志应有 warmup step=0 infer_ms≈10s+，step=1 ≈100ms

bash scripts/g2/deploy/smoke_infer_client.sh   # 端口对齐 configs/deploy/g2_pi05.yaml；首包应已是稳态
```

| 脚本 | 作用 |
|------|------|
| `deploy/export_checkpoint.sh` | 从训练 checkpoint 导出干净、可离线跨机复制的部署包（剔除 `train_state/` 与训练路径配置） |
| `deploy/serve_policy.sh` | 读取部署 YAML 后调用 G2 专属 server（默认 warmup），同时支持导出包与原训练 checkpoint |
| `deploy/smoke_infer_client.sh` | 假观测 round-trip |

## 导出干净部署包（跨 GPU 机推荐）

训练目录 `runs/<exp>/checkpoints/<step>/` 包含约 3.2 GB 的优化器状态 `train_state/` 及训练侧路径快照。需要复制到其他 GPU 机器部署时，推荐先导出干净的部署包：

```bash
# 按实验目录自动选取最新完整 checkpoint，默认导出到 runs/<exp>/exports/step_<step>
bash scripts/g2/deploy/export_checkpoint.sh --run runs/<experiment.name>

# 或指定具体 step 与输出目录
bash scripts/g2/deploy/export_checkpoint.sh \
  --checkpoint runs/<experiment.name>/checkpoints/30000 \
  --output /path/to/my_bundle
```

导出目录结构（`g2_openpi_deploy_v1`）完全自包含，无需训练数据、无需外网下载 tokenizer：

```text
step_30000/
├── policy_manifest.yaml             # 纯推理配置（不含 data.path / training / wandb）
├── norm_stats.json                  # 平铺在根目录
├── params/                          # 仅推理权重（不含 train_state/）
└── tokenizer/
    └── paligemma_tokenizer.model    # 离线 tokenizer（传 --no-tokenizer 可跳过）
```

将该目录整目录复制到目标 GPU 机器后，直接指向它启动即可：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/g2/deploy/serve_policy.sh \
  --policy.dir /path/to/step_30000
```

域控：`launcher/real/start_openpi_pi05_policy.sh`（默认加载 `config_data/policy/openpi_pi05.yaml`）。详见 [openpi-pi05-deploy-g2.md](../../../../g2_wzj_docs/ops/ml/openpi-pi05-deploy-g2.md)。

迁移不改变 step 目录内部的 `params/`、`train_state/` 和 `assets/`；旧路径兼容入口已清理，部署使用新的 runs/ 路径。已在本地对三组旧实验的最新 checkpoint 完成 GPU 加载、RTC 预热和 WebSocket smoke 推理验证。
