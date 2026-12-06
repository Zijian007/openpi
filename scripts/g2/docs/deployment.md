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
| `deploy/serve_policy.sh` | 读取部署 YAML 后调用 G2 专属 server（默认 warmup） |
| `deploy/smoke_infer_client.sh` | 假观测 round-trip |

域控：`start_openpi_pi05_infer.sh`（`openpi_pi05_client`）。详见 [openpi-pi05-deploy-g2.md](../../../../g2_wzj_docs/ops/ml/openpi-pi05-deploy-g2.md)。

迁移不改变 step 目录内部的 `params/`、`train_state/` 和 `assets/`；旧路径兼容入口已清理，部署使用新的 runs/ 路径。已在本地对三组旧实验的最新 checkpoint 完成 GPU 加载、RTC 预热和 WebSocket smoke 推理验证。
