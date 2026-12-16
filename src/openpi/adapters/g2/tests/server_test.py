import asyncio
from types import SimpleNamespace

from g2_policy_protocol.runtime import codec
from g2_policy_protocol import protocol
from g2_policy_protocol.contracts.policy import resolve_policy
import numpy as np
import pytest
import websockets

from openpi.adapters.g2.server import G2PolicyServer


@pytest.mark.parametrize("requires_joint_state", [False, True])
@pytest.mark.parametrize("arm", ["both", "right"])
def test_configured_camera_subset_and_state_source_reach_policy(requires_joint_state, arm):
    seen = []

    class Policy:
        def infer(self, obs):
            seen.append(obs)
            return {"actions": np.zeros((2, 20), np.float32)}

    class Websocket:
        request = SimpleNamespace(path="/")

        def __init__(self):
            self.sent = []

        async def send(self, payload):
            self.sent.append(codec.loads(payload, encoding=codec.encoding_from_path("/")))

        async def recv(self):
            if len(self.sent) > 1:
                raise websockets.ConnectionClosed(None, None)
            payload = protocol.build_request(
                request_id=1,
                prompt="tea",
                state=np.ones(20, np.float32),
                joint_state=np.full(16, 2, np.float32) if requires_joint_state else None,
                images={"head_color": np.zeros((224, 224, 3), np.uint8)},
                metadata=self.sent[0],
            )
            return codec.dumps(payload, encoding=codec.encoding_from_path("/"))

    server = G2PolicyServer(
        Policy(),
        image_encoding="raw",
        metadata={
            "arm": arm,
            "policy_contract": resolve_policy({"state": {"joint": {"enabled": requires_joint_state}}}, horizon=2),
            "required_cameras": ["head_color"],
            "requires_joint_state": requires_joint_state,
            "execution_steps": 10,
        },
    )
    websocket = Websocket()
    asyncio.run(server._handler(websocket))  # noqa: SLF001
    metadata, response = websocket.sent
    assert metadata["required_cameras"] == ["head_color"]
    assert metadata["requires_joint_state"] == requires_joint_state
    assert "execution_steps" not in metadata
    assert response["type"] == protocol.ACTION_TYPE
    keys = {"observation/state", "observation/pose", "observation/image", "prompt"}
    np.testing.assert_array_equal(seen[0]["observation/pose"], np.ones(20, np.float32))
    if requires_joint_state:
        keys.add("observation/joint")
    assert set(seen[0]) == keys
    expected = np.full(16, 2, np.float32) if requires_joint_state else np.ones(20, np.float32)
    np.testing.assert_array_equal(seen[0]["observation/state"], expected)


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize(
    ("quantity", "space", "dim"),
    [
        ("joint_position", "joint", 16),
    ],
)
def test_non_pose_wire_uses_shared_contract_and_rejects_private_dialect(accepted, quantity, space, dim):
    import copy

    from openpi.adapters.g2.config import POLICY_DEFAULTS

    settings = copy.deepcopy(POLICY_DEFAULTS)
    from openpi.adapters.g2.tests.geometry_test import set_joint_action

    set_joint_action(settings, quantity)
    settings["timing"]["action_horizon"] = 3
    calls = []

    class Policy:
        def infer(self, obs):
            calls.append(obs)
            return {"actions": np.ones((3, dim), np.float32)}

    class Websocket:
        request = SimpleNamespace(path="/")

        def __init__(self):
            self.sent = []

        async def send(self, message):
            self.sent.append(codec.loads(message))

        async def recv(self):
            if len(self.sent) > 1:
                raise websockets.ConnectionClosed(None, None)
            message = protocol.build_request(
                request_id=3,
                prompt="tea",
                state=np.zeros(20, np.float32),
                joint_state=np.zeros(16, np.float32),
                images={"head_color": np.zeros((224, 224, 3), np.uint8)},
                metadata=self.sent[0],
            )
            if accepted:
                message["protocol"] = "g2.openpi.v1"
            return codec.dumps(message)

    server = G2PolicyServer(
        Policy(),
        image_encoding="raw",
        metadata={
            "policy_contract": settings,
            "requires_joint_state": True,
            "required_cameras": ["head_color"],
            "action_horizon": 3,
        },
    )
    ws = Websocket()
    asyncio.run(server._handler(ws))  # noqa: SLF001
    meta, response = ws.sent
    assert meta["protocol"] == "g2.policy.v3"
    if not accepted:
        assert response["actions"].shape == (3, dim)
        assert meta["action_spec"]["control_quantity"] == quantity
        protocol.parse_response(response, request_id=3, metadata=meta)
        assert len(calls) == 1
    else:
        assert response["type"] == protocol.ERROR_TYPE
        assert calls == []


def test_joint_only_checkpoint_does_not_require_wire_pose():
    import copy

    from openpi.adapters.g2.config import POLICY_DEFAULTS
    from openpi.adapters.g2.server import connection_metadata

    settings = copy.deepcopy(POLICY_DEFAULTS)
    from openpi.adapters.g2.tests.geometry_test import set_joint_action
    from openpi.adapters.g2.tests.geometry_test import set_state_space

    set_state_space(settings, "joint")
    set_joint_action(settings, "position")
    meta = connection_metadata(
        {
            "policy_contract": settings,
            "requires_joint_state": True,
            "required_cameras": ["head_color"],
            "requires_prompt": True,
        }
    )
    assert meta["observation_spec"]["pose"] is False
    assert meta["observation_spec"]["joint"] is True
    assert meta["observation_spec"]["prompt"] is True
    assert "pose_history" not in meta["observation_spec"]["context_keys"]
    assert "execution_steps" not in meta


def test_v3_handshake_does_not_advertise_client_execution_budget():
    import copy

    from openpi.adapters.g2.config import POLICY_DEFAULTS
    from openpi.adapters.g2.server import connection_metadata

    settings = copy.deepcopy(POLICY_DEFAULTS)
    contract = connection_metadata({"policy_contract": settings, "execution_steps": 10, "action_horizon": 50})
    assert "execution_steps" not in contract
    handshake = protocol.build_metadata(**contract)
    assert handshake["protocol"] == protocol.PROTOCOL
    assert "execution_steps" not in handshake


@pytest.mark.parametrize("space", ["joint", "eef", "both"])
def test_relative_state_only_declares_references_used_by_its_space(space):
    import copy

    from openpi.adapters.g2.config import POLICY_DEFAULTS
    from openpi.adapters.g2.server import OpenPIBackend
    from openpi.adapters.g2.server import connection_metadata

    settings = copy.deepcopy(POLICY_DEFAULTS)
    from openpi.adapters.g2.tests.geometry_test import set_encoding
    from openpi.adapters.g2.tests.geometry_test import set_joint_action
    from openpi.adapters.g2.tests.geometry_test import set_state_space

    set_state_space(settings, space)
    for kind in ("pose", "joint"):
        if settings["state"][kind]["enabled"]:
            set_encoding(settings["state"][kind], "component_delta", scope="chunk", source="action")
    set_joint_action(settings, "position")
    meta = protocol.build_metadata(**connection_metadata({"policy_contract": settings, "required_cameras": []}))
    expected = ({"command_pose"} if space in ("eef", "both") else set()) | (
        {"command_joint"} if space in ("joint", "both") else set()
    )
    assert set(meta["observation_spec"]["context_keys"]) == expected
    context = {key: np.zeros(16 if key == "command_joint" else 20, np.float32) for key in expected}
    request = protocol.build_request(
        request_id=1,
        prompt="tea",
        images={},
        metadata=meta,
        state=np.zeros(20) if meta["observation_spec"]["pose"] else None,
        joint_state=np.zeros(16),
        context=context,
    )
    observed = []

    class Policy:
        def infer(self, obs):
            observed.append(obs)
            return {"actions": np.zeros((3, 16), np.float32)}

    result = OpenPIBackend(Policy(), meta).infer(request)
    assert result["actions"].shape == (3, 16)
    assert {f"observation/{key}" for key in expected} <= observed[0].keys()
    if space == "joint":
        assert "observation/pose" not in observed[0]
        assert "observation/command_pose" not in observed[0]


@pytest.mark.parametrize("checkpoint_metadata", [None, {}, {"policy_contract": {}}, {"policy_contract": "invalid"}])
def test_g2_server_rejects_missing_checkpoint_contract(checkpoint_metadata):
    with pytest.raises(ValueError, match="checkpoint policy_contract"):
        G2PolicyServer(None, metadata=checkpoint_metadata)


def test_contract_controls_joint_requirement_frequency_and_horizon():
    from openpi.adapters.g2.server import connection_metadata

    contract = resolve_policy({"state": {"joint": {"enabled": True}}, "timing": {"sample_hz": 20}}, horizon=7)
    checkpoint_metadata = {"policy_contract": contract, "requires_joint_state": False, "policy_hz": 99}
    handshake = protocol.build_metadata(**connection_metadata(checkpoint_metadata))
    assert handshake["requires_joint_state"] is True
    assert handshake["observation_spec"]["joint"] is True
    assert handshake["policy_hz"] == 20
    assert handshake["action_horizon"] == 7
    assert checkpoint_metadata["requires_joint_state"] is False
    with pytest.raises(ValueError, match="action_horizon.*disagrees"):
        connection_metadata({**checkpoint_metadata, "action_horizon": 8})


def test_connection_metadata_uses_checkpoint_image_size_and_exposes_model_identity():
    from openpi.adapters.g2.server import connection_metadata

    contract = resolve_policy({}, horizon=4)
    meta = connection_metadata(
        {
            "policy_contract": contract,
            "required_cameras": ["head_color", "hand_right_color"],
            "image_size": [320, 240],
            "policy_type": "pi05",
            "checkpoint_id": "demo_exp:step_1000",
            "rtc_supported": True,
            "rtc_soft_overlap_steps": 5,
            "rtc_prefix_attention_schedule": "exp",
            "rtc_max_guidance_weight": 10.0,
            "rtc_prefix_weighting": "delay_plus_soft_overlap",
        }
    )
    assert meta["image_sizes"] == {"head_color": [320, 240], "hand_right_color": [320, 240]}
    assert meta["extensions"]["policy_type"] == "pi05"
    assert meta["extensions"]["checkpoint_id"] == "demo_exp:step_1000"
    assert meta["extensions"]["rtc_soft_overlap_steps"] == 5
    assert meta["extensions"]["rtc_prefix_attention_schedule"] == "exp"
    assert meta["extensions"]["rtc_max_guidance_weight"] == 10.0
    assert meta["extensions"]["rtc_prefix_weighting"] == "delay_plus_soft_overlap"

    meta_full_overlap = connection_metadata(
        {
            "policy_contract": contract,
            "required_cameras": ["head_color"],
            "rtc_supported": True,
            "rtc_soft_overlap_steps": None,
            "rtc_prefix_attention_schedule": "exp",
            "rtc_max_guidance_weight": 10.0,
            "rtc_prefix_weighting": "delay_plus_soft_overlap",
        }
    )
    assert "rtc_soft_overlap_steps" in meta_full_overlap["extensions"]
    assert meta_full_overlap["extensions"]["rtc_soft_overlap_steps"] is None
    assert meta_full_overlap["extensions"]["rtc_prefix_attention_schedule"] == "exp"


def test_load_deploy_config_parses_nested_rtc_and_rejects_flat_keys(tmp_path):
    import importlib.util
    from pathlib import Path
    import sys

    script_path = Path(__file__).resolve().parents[5] / "scripts" / "g2" / "deploy" / "serve_policy.py"
    spec = importlib.util.spec_from_file_location("g2_serve_policy_cfg_test", script_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    default_cfg = Path(__file__).resolve().parents[5] / "scripts" / "g2" / "configs" / "deploy" / "g2_pi05.yaml"
    args = module.load_deploy_config(default_cfg)
    assert args.rtc is True
    assert args.rtc_soft_overlap_steps is None
    assert args.rtc_prefix_attention_schedule == "exp"
    assert args.rtc_max_guidance_weight == 10.0

    legacy_yaml = tmp_path / "legacy.yaml"
    legacy_yaml.write_text(
        "checkpoint: /tmp/ckpt\n"
        "server:\n"
        "  host: 0.0.0.0\n"
        "  port: 8001\n"
        "  image_encoding: jpeg\n"
        "  warmup: true\n"
        "  record: false\n"
        "  rtc: true\n"
        "  rtc_soft_overlap_steps: 5\n"
        "  rtc_guidance: 10.0\n"
        "runtime:\n"
        "  gpus: [0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="server config fields"):
        module.load_deploy_config(legacy_yaml)

    # Reject non-finite guidance, null host, invalid port, and invalid disabled-RTC fields.
    bad_nan_yaml = tmp_path / "bad_nan.yaml"
    bad_nan_yaml.write_text(
        "checkpoint: /tmp/step\n"
        "server:\n"
        "  host: 0.0.0.0\n"
        "  port: 8001\n"
        "  image_encoding: jpeg\n"
        "  warmup: true\n"
        "  record: false\n"
        "  rtc:\n"
        "    enabled: false\n"
        "    soft_overlap_steps: 5\n"
        "    prefix_attention_schedule: exp\n"
        "    max_guidance_weight: .inf\n"
        "runtime:\n"
        "  gpus: [0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="finite positive"):
        module.load_deploy_config(bad_nan_yaml)

    bad_host_yaml = tmp_path / "bad_host.yaml"
    bad_host_yaml.write_text(
        "checkpoint: /tmp/step\n"
        "server:\n"
        "  host: null\n"
        "  port: 8001\n"
        "  image_encoding: jpeg\n"
        "  warmup: true\n"
        "  record: false\n"
        "  rtc:\n"
        "    enabled: true\n"
        "    soft_overlap_steps: 5\n"
        "    prefix_attention_schedule: exp\n"
        "    max_guidance_weight: 10.0\n"
        "runtime:\n"
        "  gpus: [0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="host must be a nonempty string"):
        module.load_deploy_config(bad_host_yaml)

    with pytest.raises(ValueError, match="port must be an integer"):
        module.validate_args(module.Args(policy=module.Checkpoint(dir="/tmp/step"), port=0))
    with pytest.raises(ValueError, match="rtc_soft_overlap_steps"):
        module.validate_args(
            module.Args(policy=module.Checkpoint(dir="/tmp/step"), rtc=False, rtc_soft_overlap_steps=-1)
        )
    with pytest.raises(ValueError, match="rtc_prefix_attention_schedule"):
        module.validate_args(
            module.Args(policy=module.Checkpoint(dir="/tmp/step"), rtc=False, rtc_prefix_attention_schedule="cosine")
        )
    with pytest.raises(ValueError, match="finite positive"):
        module.validate_args(
            module.Args(policy=module.Checkpoint(dir="/tmp/step"), rtc=False, rtc_max_guidance_weight=float("nan"))
        )


def test_warmup_observation_uses_valid_unit_rotations_and_matches_backend_state_priority():
    import importlib.util
    import sys
    from openpi.adapters.g2 import config as g2_config

    path = g2_config.PROJECT_ROOT / "scripts/g2/deploy/serve_policy.py"
    spec = importlib.util.spec_from_file_location("g2_serve_policy_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    contract = resolve_policy({"state": {"joint": {"enabled": True}}}, horizon=2)
    policy = SimpleNamespace(
        metadata={
            "policy_contract": contract,
            "required_cameras": ["head_color"],
            "image_size": [224, 224],
            "arm": "both",
        }
    )
    obs = module._warmup_observation(policy)
    assert obs["observation/state"].shape == (16,)
    np.testing.assert_array_equal(obs["observation/pose"][3:9], [1, 0, 0, 0, 1, 0])
    np.testing.assert_array_equal(obs["observation/pose"][13:19], [1, 0, 0, 0, 1, 0])
