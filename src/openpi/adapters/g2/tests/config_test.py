import dataclasses
from unittest.mock import patch

import pytest
import yaml

from openpi.adapters.g2 import config as g2_config


def test_g2_paths_group_one_experiment_and_leave_native_paths_unchanged(tmp_path):
    from openpi.training.config import TrainConfig

    settings = g2_config.resolve_settings(g2_config.load_settings(), {
        "checkpoint_base_dir": str(tmp_path / "runs"),
        "assets_base_dir": str(tmp_path / "cache"),
        "exp_name": "test_run",
    })
    config = g2_config.build_train_config(settings)
    assert config.checkpoint_dir == tmp_path / "runs/test_run/checkpoints"
    assert config.assets_dirs == g2_config.normalization_cache_dir(settings)
    native = TrainConfig(name="native", exp_name="run", checkpoint_base_dir=str(tmp_path))
    assert native.checkpoint_dir == tmp_path / "native/run"


def test_normalization_fingerprint_tracks_semantics_but_not_run_name_or_finetuning():
    import copy

    settings = g2_config.load_settings()
    cache = g2_config.normalization_cache_dir(settings)
    other = copy.deepcopy(settings)
    other["experiment"]["name"] = "another_run"
    other["finetuning"]["vision"]["mode"] = "full"
    assert g2_config.normalization_cache_dir(other) == cache
    other["policy"]["action"]["pose"]["method"] = "se3"
    assert g2_config.normalization_cache_dir(other) != cache
    other = copy.deepcopy(settings)
    other["normalization"]["max_frames"] = 100
    assert g2_config.normalization_cache_dir(other) != cache


def test_yaml_off_is_text_and_scientific_notation_is_numeric(tmp_path):
    path = tmp_path / "scalars.yaml"
    path.write_text("logging: {wandb: {mode: off}}\ntraining: {lr_schedule: {peak_lr: 1e-5}}\ncheckpoints: {resume: false}")
    assert g2_config.read_yaml(path) == {
        "logging": {"wandb": {"mode": "off"}},
        "training": {"lr_schedule": {"peak_lr": 1e-5}},
        "checkpoints": {"resume": False},
    }


@pytest.mark.parametrize(
    "overrides",
    [{}, {"arm": "right"}, {"language_mode": "full"}, {"vision_mode": "frozen"}],
)
def test_build_config_preserves_model_data_and_lr_settings(overrides):
    settings = g2_config.resolve_settings(g2_config.load_settings(), overrides)
    config = g2_config.build_train_config(settings)
    assert config.model.action_horizon == 50
    assert config.data.repo_id == g2_config.asset_id(settings)
    assert config.data.policy == settings["policy"]
    assert config.lr_schedule.decay_steps == config.num_train_steps == 50000
    assert (
        g2_config.normalize_settings(yaml.safe_load(config.checkpoint_assets[g2_config.CHECKPOINT_CONFIG])["settings"])
        == settings
    )


@pytest.mark.parametrize("preset", ["low_mem", "vlm_lora_action_full"])
@pytest.mark.parametrize("vision_rank", [0, 4, 16])
def test_checkpoint_snapshot_is_self_contained_after_yaml_is_edited(tmp_path, preset, vision_rank):
    settings = g2_config.resolve_settings(
        g2_config.load_settings(),
        {"action_horizon": 30, "arm": "right", "action_expert_mode": "lora" if preset == "low_mem" else "full"},
    )
    settings["data"]["cameras"] = ["head_color"]
    settings["finetuning"]["vision"]["lora"].update(rank=vision_rank, alpha=8.0)
    settings["finetuning"]["vision"]["mode"] = "lora" if vision_rank else "frozen"
    config = g2_config.build_train_config(settings)
    snapshot = tmp_path / g2_config.CHECKPOINT_CONFIG
    snapshot.write_text(yaml.safe_dump(yaml.safe_load(config.checkpoint_assets[g2_config.CHECKPOINT_CONFIG])))
    # Loading a checkpoint must not merge in today's template settings.
    with patch("openpi.adapters.g2.config.load_settings", side_effect=AssertionError("must not reload template")):
        payload = g2_config.read_yaml(snapshot)
        restored = g2_config.build_train_config(
            g2_config.normalize_settings(payload["settings"]), tuple(payload["extra_args"])
        )
    assert restored.model.action_horizon == 30
    assert restored.data.arm == "right"
    assert restored.data.cameras == ("head_color",)
    assert restored.policy_metadata["action_horizon"] == 30
    assert restored.model == config.model


def test_norm_and_train_workers_use_identical_resolved_settings(tmp_path):
    # Exercise the actual stage dispatch without reading a dataset or initializing a model.
    import importlib.util
    import sys
    import types

    script = g2_config.PROJECT_ROOT / "scripts/g2/train/train_pipeline.py"
    spec = importlib.util.spec_from_file_location("g2_pipeline_worker_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = g2_config.resolve_settings(g2_config.load_settings(), {"arm": "left", "action_horizon": 25})
    settings["checkpoints"]["assets_dir"] = str(tmp_path / "custom-assets")
    settings["training"]["batch_size"] = 3
    settings["data"]["cameras"] = ["head_color"]
    snapshot = tmp_path / "resolved.yaml"
    snapshot.write_text(yaml.safe_dump({"settings": g2_config.public_settings(settings), "extra_args": []}))
    captured = []

    def compute(config, max_frames=None):
        captured.append(config)
        (config.assets_dirs / config.data.repo_id).mkdir(parents=True)

    fake_norm = types.ModuleType("compute_norm_stats")
    fake_norm.compute_norm_stats = compute
    fake_train = types.ModuleType("train")
    fake_train.main = captured.append
    with patch.dict(sys.modules, {"compute_norm_stats": fake_norm, "train": fake_train}), patch.dict("os.environ"):
        module.main(["--stage", "norm", "--resolved-config", str(snapshot)])
        module.main(["--stage", "train", "--resolved-config", str(snapshot)])
    norm, train = captured
    assert dataclasses.asdict(norm.model) == dataclasses.asdict(train.model)
    assert norm.data == train.data
    assert norm.assets_dirs == train.assets_dirs
    assert norm.batch_size == train.batch_size == 3
    assert norm.data.cameras == ("head_color",)
    assert norm.model.action_horizon == 25


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("policy", "action", "space"), "joint"),
        (("training", "batch_size"), 0),
        (("training", "batch_size"), True),
        (("training", "num_train_steps"), 5),
        (("checkpoints", "overwrite"), "false"),
        (("finetuning", "vision", "lora", "rank"), -1),
        (("finetuning", "vision", "lora", "rank"), True),
        (("finetuning", "vision", "lora", "rank"), 2.5),
        (("finetuning", "vision", "lora", "alpha"), 0),
        (("finetuning", "vision", "lora", "alpha"), float("inf")),
        (("data", "cameras"), ["hand_left_color"]),
        (("data", "cameras"), ["head_color", "head_color"]),
        (("data", "path"), "hf://org/outside"),
    ],
)
def test_invalid_yaml_fails_before_training(path, value):
    settings = g2_config.load_settings()
    target = settings
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match="must|exceed|requires"):
        g2_config.validate_settings(settings)


def test_wrist_only_cameras_are_valid_for_the_selected_arm():
    settings = g2_config.load_settings()
    settings["experiment"]["arm"] = "right"
    settings["data"]["cameras"] = ["hand_right_color"]
    g2_config.validate_settings(settings)
    assert g2_config.selected_cameras(settings) == ("hand_right_color",)


def test_smoke_uses_valid_schedule_and_disables_wandb():
    settings = g2_config.resolve_settings(g2_config.load_settings(), {"smoke": True})
    config = g2_config.build_train_config(settings)
    assert config.num_train_steps == 20
    assert config.batch_size == 1
    assert config.lr_schedule.decay_steps > config.lr_schedule.warmup_steps
    assert not config.wandb_enabled


def test_yaml_accepts_wandb_on_and_scientific_learning_rate(tmp_path):
    path = tmp_path / "experiment.yaml"
    path.write_text("logging:\n  wandb:\n    mode: on\ntraining:\n  lr_schedule:\n    peak_lr: 1e-5\n")
    settings = g2_config.resolve_settings(g2_config.load_settings(path), {})
    assert settings["wandb"]["mode"] == "on"
    assert settings["training"]["peak_lr"] == 1e-5


@pytest.mark.parametrize(
    ("state_space", "representation"), [("eef", "component_delta"), ("eef", "absolute"), ("joint", "absolute")]
)
@pytest.mark.parametrize("preset", ["low_mem", "vlm_lora_action_full"])
def test_serving_restores_checkpoint_settings_before_loading_model(
    tmp_path, monkeypatch, state_space, representation, preset
):
    import types

    from openpi.adapters.g2 import policy as policy_config
    from openpi.adapters.g2 import presets as g2_configs
    from openpi.models import model as model_lib
    from openpi.models import pi0_config
    from openpi.policies import policy as policy_lib
    from openpi.training import config as config_lib

    settings = g2_config.resolve_settings(
        g2_config.load_settings(),
        {
            "arm": "right",
            "action_horizon": 30,
            "action_expert_mode": "lora" if preset == "low_mem" else "full",
        },
    )
    from openpi.adapters.g2.tests.geometry_test import set_encoding
    from openpi.adapters.g2.tests.geometry_test import set_state_space

    set_state_space(settings["policy"], state_space)
    set_encoding(
        settings["policy"]["action"]["pose"],
        representation,
        scope="chunk" if representation != "absolute" else None,
    )
    settings["data"]["cameras"] = ["head_color"]
    settings = g2_config.normalize_settings(g2_config.public_settings(settings))
    snapshot = tmp_path / "assets" / g2_config.CHECKPOINT_CONFIG
    snapshot.parent.mkdir()
    snapshot.write_text(yaml.safe_dump({"settings": g2_config.public_settings(settings), "extra_args": []}))
    loaded_models = []

    def load(model_config, params):
        loaded_models.append(model_config)
        return object()

    monkeypatch.setattr(policy_config.download, "maybe_download", lambda path: tmp_path)
    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: {})
    monkeypatch.setattr(pi0_config.Pi0Config, "load", load)
    monkeypatch.setattr(g2_configs.LeRobotG2DataConfig, "create", lambda *args: config_lib.DataConfig(asset_id="test"))
    monkeypatch.setattr(policy_lib, "Policy", lambda *args, **kwargs: types.SimpleNamespace(**kwargs))
    policy = policy_config.create_trained_policy(tmp_path, norm_stats={})
    assert len(loaded_models) == 1
    assert loaded_models[0] == g2_config.build_train_config(settings).model
    assert policy.metadata["action_horizon"] == 30
    assert policy.metadata["required_cameras"] == ["head_color"]
    assert policy.metadata["requires_joint_state"] == (state_space == "joint")
    assert "execution_steps" not in policy.metadata
    assert policy.metadata["policy_contract"] == settings["policy"]


@pytest.mark.parametrize("arm", ["both", "right"])
def test_yaml_camera_selection_reaches_dataset_transforms(tmp_path, monkeypatch, arm):
    import numpy as np

    from openpi import transforms
    from openpi.training import config as config_lib

    settings = g2_config.resolve_settings(g2_config.load_settings(), {"arm": arm})
    settings["data"]["cameras"] = ["head_color"]
    config = g2_config.build_train_config(settings)
    monkeypatch.setattr(config_lib.DataConfigFactory, "_load_norm_stats", lambda *args: None)
    monkeypatch.setattr(config_lib.ModelTransformFactory, "__call__", lambda *args: transforms.Group())
    data_config = config.data.create(tmp_path, config.model)
    sample = {
        "observation.images.head_color": np.ones((224, 224, 3), np.uint8),
        "state.pose": np.arange(20, dtype=np.float32),
        "action.pose": np.zeros((50, 20), np.float32),
        "prompt": "tea",
    }
    for transform in (*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs):
        sample = transform(sample)
    assert sample["state"].shape == ((20,) if arm == "both" else (10,))
    assert not sample["image_mask"]["left_wrist_0_rgb"]
    assert not sample["image_mask"]["right_wrist_0_rgb"]


def test_single_source_checkpoint_persists_asset_id_across_project_roots(tmp_path, monkeypatch):
    import types

    from openpi.adapters.g2 import data as g2_data
    from openpi.adapters.g2 import policy as g2_policy
    from openpi.models import model as model_lib
    from openpi.models import pi0_config
    from openpi.policies import policy as policy_lib
    from openpi.training import config as config_lib

    train_root = tmp_path / "machine_a/openpi"
    deploy_root = tmp_path / "machine_b/openpi"
    train_root.mkdir(parents=True)
    deploy_root.mkdir(parents=True)

    monkeypatch.setattr(g2_config, "PROJECT_ROOT", train_root)
    settings = g2_config.load_settings()
    settings["data"]["root"] = "./data"
    settings["data"]["path"] = "vr/Sing_TeaPi/lerobot_v21"
    expected_asset_id = g2_config.asset_id(settings)

    train_config = g2_config.build_train_config(settings)
    assert train_config.data.assets.asset_id == expected_asset_id
    saved_yaml = train_config.checkpoint_assets[g2_config.CHECKPOINT_CONFIG]
    saved_payload = yaml.safe_load(saved_yaml)
    assert saved_payload["asset_id"] == expected_asset_id

    checkpoint = tmp_path / "ckpt"
    snapshot = checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG
    snapshot.parent.mkdir(parents=True)
    snapshot.write_text(saved_yaml)

    # Simulate deploying the checkpoint from a different repo location on another host.
    monkeypatch.setattr(g2_config, "PROJECT_ROOT", deploy_root)
    assert g2_config.asset_id(settings) != expected_asset_id
    seen_asset_ids = []

    def capture_create(self, assets_dirs, model_config):
        seen_asset_ids.append(self.assets.asset_id)
        return config_lib.DataConfig(asset_id=self.assets.asset_id)

    monkeypatch.setattr(g2_policy.download, "maybe_download", lambda path: checkpoint)
    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: {})
    monkeypatch.setattr(pi0_config.Pi0Config, "load", lambda *args: object())
    monkeypatch.setattr(g2_data.LeRobotG2DataConfig, "create", capture_create)
    monkeypatch.setattr(policy_lib, "Policy", lambda *args, **kwargs: types.SimpleNamespace(**kwargs))

    g2_policy.create_trained_policy(checkpoint, norm_stats={})
    assert seen_asset_ids == [expected_asset_id]


def test_flexible_state_presets_and_image_history_layout(tmp_path):
    import numpy as np

    from openpi.adapters.g2.transforms import G2Inputs

    # 1. Gripper-only preset: 1-D state per arm, latest image layout.
    grip_yaml = tmp_path / "grip.yaml"
    grip_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "grip_only", "arm": "right"},
                "policy": {"preset": "umi_se3_gripper_only"},
                "data": {"path": "vr/demo"},
            }
        )
    )
    grip_settings = g2_config.resolve_settings(g2_config.load_settings(grip_yaml, local_config=None), {})
    assert g2_config.state_dimension(grip_settings) == 1
    assert grip_settings["model"]["discrete_state_input"] is True
    assert grip_settings["model"]["input_layout"] == "pi05_latest_image_v1"
    assert g2_config.describe_policy(grip_settings)["state_column"] == "state.pose"

    # 2. Vision-only preset: 0-D state auto-disables discrete_state_input and emits 1-D zero placeholder.
    vis_yaml = tmp_path / "vision.yaml"
    vis_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "vision_only", "arm": "right"},
                "policy": {"preset": "umi_se3_vision_only"},
                "data": {"path": "vr/demo"},
            }
        )
    )
    vis_settings = g2_config.resolve_settings(g2_config.load_settings(vis_yaml, local_config=None), {})
    assert g2_config.state_dimension(vis_settings) == 0
    assert vis_settings["model"]["discrete_state_input"] is False
    assert g2_config.describe_policy(vis_settings)["state_column"] == "none"

    g2_in = G2Inputs(policy=vis_settings["policy"], arm="right", cameras=("hand_right_color",), input_layout="pi05_latest_image_v1")
    out = g2_in({"observation/wrist_image_right": np.zeros((224, 224, 3), dtype=np.uint8), "prompt": "pick"})
    np.testing.assert_array_equal(out["state"], np.zeros((1,), dtype=np.float32))

    # Explicit discrete_state_input: true on vision-only state is rejected.
    bad_vis = tmp_path / "bad_vision.yaml"
    bad_vis.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "bad_vision", "arm": "right"},
                "policy": {"preset": "umi_se3_vision_only"},
                "model": {"discrete_state_input": True},
                "data": {"path": "vr/demo"},
            }
        )
    )
    with pytest.raises(ValueError, match="discrete_state_input: false"):
        g2_config.resolve_settings(g2_config.load_settings(bad_vis, local_config=None), {})

    # 3. policy.timing.image_history: contact_sheet maps to pi05_flat_history_v1.
    cs_yaml = tmp_path / "contact.yaml"
    cs_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "contact_sheet", "arm": "right"},
                "policy": {"preset": "umi_se3", "timing": {"image_history": "contact_sheet"}},
                "data": {"path": "vr/demo"},
            }
        )
    )
    cs_settings = g2_config.resolve_settings(g2_config.load_settings(cs_yaml, local_config=None), {})
    assert cs_settings["model"]["input_layout"] == "pi05_flat_history_v1"
