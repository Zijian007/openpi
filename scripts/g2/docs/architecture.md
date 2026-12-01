# G2 适配架构

[返回入口](../README.md) · [策略配置](policy.md)

OpenPI 与 lerobot-finetune 环境、cache、W&B 和 checkpoint 都不互通。域控走公共 `g2.policy.v3`，模型差异留在 GPU 适配器。

## 通信

G2 使用相邻 `g2-policy-protocol` 的 `g2.policy.v3`。控制量、观测、时间和 reset 都通过能力声明；见 [Policy 配置](policy.md#快照和部署)。
协议通过 G2 extra 安装，源码、wheel、更新与验证统一见[协议安装教程](../../../../g2-policy-protocol/docs/install.md)；OpenPI 的 GPU 与视频环境见[环境安装](environment.md)。训练直接使用 `.venv/bin/python`，服务通过 `uv run --no-sync --extra g2` 使用项目环境，启动时不修改依赖。

G2 入口是 `G2PolicyServer`。共享 `PolicyServer` 负责连接、消息校验和模型工作线程中的图像解码，向 backend 提供 `Observation`；适配层把 RGB 当前帧/历史及数值观测映射成模型内部的 `observation/*`，处理 RTC 和单臂扩展。默认 MessagePack，client 连接 `?encoding=json` 时整段会话用 JSON。域控和 GPU 需同步共享库；backend 的 Python 接口需与运行时一起更新。

## 适配层

G2 逻辑在 `openpi.adapters.g2`，启动入口在 `scripts/g2/`，依赖方向为 G2 → 原生 OpenPI：

- `g2_policy_protocol.contracts`：磁盘布局、`policy.state/action/timing` 语义和组合校验；只依赖标准库。`g2_policy_protocol.capabilities` 将语义推导为服务能力。
- `g2_policy_protocol.processing`：`encoding` 统一状态/动作编码，`geometry` 负责位姿几何，`temporal_dataset` 按时间采样。PI05 输入布局与历史拼图归本仓库 `pi05_inputs.py`，训练和部署共用。
- `config.py`：YAML 读取、原生配置校验与训练配置构建；预览时不加载模型。
- `training_config.py`：本仓库训练 YAML 的版本、入口字段检查、原生字段映射和 checkpoint 快照；不依赖协议包或模型框架。
- `presets.py`：Pi05 模型模板与模块冻结规则；导入时不读当前 YAML。
- `contract.py`：相机 ID 到 OpenPI 观测键；磁盘契约从 `g2_policy_protocol.contracts.dataset` 导入，几何从 `g2_policy_protocol.processing.geometry` 导入。
- `data.py` / `transforms.py`：数据集接入、选臂、状态和动作编码。图像准备独立于状态维度。
- `policy.py`：先恢复 G2 配置，再委托原生 loader；包装推理结果，处理单臂扩展。
- `server.py`：已解码观测到 OpenPI 键的映射、JPEG 传输预热、metadata；网络请求的解码与计时由共享运行时负责。
- `scripts/g2/deploy/serve_policy.py`：启动参数、预热与服务。
- `src/openpi/adapters/g2/tests/`：适配层回归。
- `scripts/g2/tests/`：训练/部署入口回归。

原生模型、loss、优化器和 DataLoader 不含 G2 分支。原生配置注册表不注册 G2；训练配置由 `load_settings / resolve_settings / build_train_config` 构建。G2 checkpoint 用 `openpi.adapters.g2.policy.create_trained_policy`。checkpoint 只走通用 `checkpoint_assets` 文本接口。

## 磁盘与部署契约

两套训练入口共用磁盘契约和能力推导。服务返回完整 H 帧，执行预算留在客户端；历史与参考由显式上下文提供。详见[架构与数据链路](../../../../g2-policy-protocol/README.md#职责划分)；跨框架联调命令见[跨仓库验证](../../../../g2-policy-protocol/README.md#跨仓库验证)。


G2 握手从 checkpoint 的已解析 `policy_contract` 生成；缺少契约时在 warmup 或服务构造阶段直接报错，不使用默认频率/单帧回退。动作频率与 horizon 从契约推导，已有 horizon 声明必须一致。公共协议 `types.py` 提供握手结构类型，`build_metadata` 从 `observation_spec.joint` 派生 `requires_joint_state`；JSON/MessagePack 字段与 `g2.policy.v3` 保持不变。
