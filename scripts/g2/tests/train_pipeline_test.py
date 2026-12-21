from contextlib import redirect_stdout
import copy
from io import BytesIO
from io import StringIO
import json
import os
from pathlib import Path
import pty
import re
import subprocess
import sys
import termios
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))

from train_pipeline import _check_dataset
from train_pipeline import _parse_argv
from train_pipeline import _resolve
from train_pipeline import _run_command
from train_pipeline import main
from train_pipeline import normalize_child_status

from openpi.adapters.g2 import config as g2_config


@pytest.fixture(autouse=True)
def wandb_check():
    # Pipeline tests never contact an external logging service.
    with patch("train_pipeline.check_wandb") as check:
        yield check


def resolve(argv):
    args, _ = _parse_argv(list(argv))
    with patch.dict(os.environ, {}, clear=True):
        return _resolve(args)



def write_resume_checkpoint(root, settings, step=1400, extra_args=()):
    checkpoint = root / str(step)
    for item in ("params", "train_state", "assets"):
        (checkpoint / item).mkdir(parents=True, exist_ok=True)
    (checkpoint / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 1}))
    for item in ("params", "train_state"):
        (checkpoint / item / "_METADATA").write_text("{}")
    (checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG).write_text(yaml.safe_dump({
        "settings": g2_config.public_settings(settings), "extra_args": list(extra_args),
    }))
    norm = checkpoint / "assets" / g2_config.asset_id(settings) / "norm_stats.json"
    norm.parent.mkdir(parents=True, exist_ok=True)
    norm.write_text('{"norm_stats": {}}')
    return checkpoint

def test_yaml_defaults_and_cli_override():
    settings = resolve(["--batch-size", "3", "--steps", "40000"])
    assert settings["experiment"]["name"] == "g2_experiment"
    assert settings["training"]["batch_size"] == 3
    assert settings["training"]["num_train_steps"] == 40000
    assert settings["checkpoints"]["overwrite"] is False


@pytest.mark.parametrize("fails", [False, True])
def test_wandb_is_checked_before_norm_or_training(tmp_path, wandb_check, fails):
    events = []

    def check(**kwargs):
        assert kwargs["enabled"]
        events.append("wandb")
        if fails:
            raise RuntimeError("W&B preflight failed")

    wandb_check.side_effect = check
    args = ["--wandb", "on", "--checkpoint-base-dir", str(tmp_path / "checkpoints"),
            "--assets-base-dir", str(tmp_path / "assets")]
    with patch("train_pipeline._check_dataset"), patch(
        "train_pipeline._run_command", side_effect=lambda command, **kwargs: events.append(command[-1])
    ):
        if fails:
            with pytest.raises(RuntimeError, match="W&B preflight failed"):
                main(args)
            assert events == ["wandb"]
        else:
            main(args)
            assert events == ["wandb", "norm", "train"]
    if fails:
        assert not (tmp_path / "checkpoints").exists()
    else:
        assert (tmp_path / "checkpoints/g2_experiment/g2_train_config.yaml").is_file()
        assert (tmp_path / "checkpoints/g2_experiment/train.log").is_file()
    assert not (tmp_path / "assets").exists()


@pytest.mark.parametrize("flags", [["--dry-run"], ["--norm-only"]])
def test_preview_and_norm_only_skip_wandb_check(tmp_path, wandb_check, flags):
    with patch("train_pipeline._check_dataset"), patch("train_pipeline._run_command"):
        main(["--checkpoint-base-dir", str(tmp_path / "checkpoints"),
              "--assets-base-dir", str(tmp_path / "assets"), *flags])
    wandb_check.assert_not_called()


def test_common_cli_and_single_entry_validation():
    with patch.object(g2_config, "validate_settings", wraps=g2_config.validate_settings) as validate:
        settings = resolve(["--steps", "40000", "--peak-lr", "1e-5"])
    validate.assert_called_once()
    assert settings["training"]["num_train_steps"] == 40000
    assert settings["training"]["peak_lr"] == 1e-5


def test_smoke_overrides_yaml_but_explicit_cli_wins():
    settings = resolve(["--smoke"])
    assert settings["training"]["batch_size"] == 1
    assert settings["training"]["num_train_steps"] == 20
    assert settings["experiment"]["name"].startswith("g2_vr_smoke_")
    settings = resolve(["--smoke", "--batch-size", "2", "--steps", "5", "--exp-name", "my_smoke"])
    assert settings["training"]["batch_size"] == 2
    assert settings["training"]["num_train_steps"] == 5
    assert settings["experiment"]["name"] == "my_smoke"


def test_custom_yaml_merges_without_repeating_all_fields(tmp_path):
    config = tmp_path / "train.yaml"
    config.write_text("experiment:\n  name: new_run\ntraining:\n  batch_size: 2\n")
    settings = resolve(["--config", str(config)])
    assert settings["experiment"]["name"] == "new_run"
    assert settings["training"]["batch_size"] == 2
    assert settings["training"]["num_train_steps"] == 50000


def test_preview_reports_environment_gpu_selection_and_fsdp_grouping(tmp_path, capsys):
    path = tmp_path / "devices.yaml"
    path.write_text("runtime:\n  gpus: [3]\n  fsdp_devices: 2\n")
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "1,2"}, clear=True):
        main(["--config", str(path), "--dry-run"])
    output = capsys.readouterr().out
    assert "GPU selection: 1,2 | FSDP devices/group: 2 | data-parallel groups: 1" in output
    assert "global batch: 8 | batch/GPU: 4" in output


@pytest.mark.parametrize("text", ["training:\n  batch_szie: 2\n", "training:\n  batch_size: 2\n  batch_size: 3\n"])
def test_rejects_typo_and_duplicate_yaml_keys(tmp_path, text):
    config = tmp_path / "bad.yaml"
    config.write_text(text)
    with pytest.raises(ValueError, match="Unknown|Duplicate"):
        resolve(["--config", str(config)])


def test_runtime_environment_overrides_yaml():
    from train_pipeline import _setup_runtime

    args, _ = _parse_argv([])
    with patch.dict(os.environ, {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.7"}, clear=True):
        settings = _resolve(args)
        assert settings["runtime"]["gpus"] == [0]
        assert settings["runtime"]["mem_fraction"] == 0.7
        _setup_runtime(settings)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}, clear=False):
        _setup_runtime(settings)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_dry_run_does_not_check_data_or_launch_children():
    out = StringIO()
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("train_pipeline._check_dataset") as check,
        patch("train_pipeline._run_command") as run,
        redirect_stdout(out),
    ):
        main(["--dry-run", "--data-path", "does/not/exist"])
    check.assert_not_called()
    run.assert_not_called()
    assert "does/not/exist" in out.getvalue()


@pytest.mark.parametrize(
    ("launcher", "mode_args", "script_config"),
    [
        ("train_pipeline.sh", [], None),
        ("train_pipeline.sh", [], "scripts/g2/configs/selected experiment.yaml"),
        ("train_smoke.sh", ["--smoke"], None),
        ("compute_norm_stats.sh", ["--norm-only"], None),
    ],
)
@pytest.mark.parametrize("cli_mode", ["default", "flag_config", "positional_config", "resume_from"])
def test_shell_training_entries_forward_selected_yaml_and_overrides(
    tmp_path, launcher, mode_args, script_config, cli_mode
):
    # Capture the launcher command without starting training or relying on missing data.
    root = tmp_path / "project"
    entry = root / "scripts/g2/train" / launcher
    entry.parent.mkdir(parents=True)
    script = (g2_config.PROJECT_ROOT / "scripts/g2/train" / launcher).read_text()
    selection = re.search(r'^G2_TRAIN_CONFIG="([^"]+)"', script, re.MULTILINE)
    default_config = selection.group(1) if selection else "scripts/g2/configs/train/default.yaml"
    if script_config is not None:
        script = script.replace(f'G2_TRAIN_CONFIG="{default_config}"', f'G2_TRAIN_CONFIG="{script_config}"')
    entry.write_text(script)
    (root / "scripts/g2/_env.sh").write_text((g2_config.PROJECT_ROOT / "scripts/g2/_env.sh").read_text())
    interpreter = root / ".venv/bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    interpreter.chmod(0o755)
    custom_yaml = str(tmp_path / "custom experiment.yaml")
    if cli_mode == "default":
        cli_args = []
        expected = ["scripts/g2/train/train_pipeline.py", "--config", script_config or default_config, *mode_args]
    elif cli_mode == "flag_config":
        cli_args = ["--config", custom_yaml, "--batch-size", "3", "--dry-run"]
        expected = ["scripts/g2/train/train_pipeline.py", *mode_args, *cli_args]
    elif cli_mode == "positional_config":
        cli_args = [custom_yaml, "--batch-size", "3", "--dry-run"]
        expected = ["scripts/g2/train/train_pipeline.py", *mode_args, "--config", custom_yaml, "--batch-size", "3", "--dry-run"]
    else:
        cli_args = ["--resume-from", str(tmp_path / "runs/demo"), "--steps", "60000"]
        expected = ["scripts/g2/train/train_pipeline.py", *mode_args, *cli_args]
    result = subprocess.run(
        ["bash", str(entry), *cli_args],
        cwd=tmp_path,
        env={
            **os.environ,
            "HOME": str(tmp_path / "home"),
            "OPENPI_DATA_HOME": str(tmp_path / "cache"),
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == expected


@pytest.mark.parametrize("config_style", ["flag", "positional", "relative_positional"])
def test_shell_custom_yaml_preview_from_outside_repo(tmp_path, config_style):
    config = tmp_path / "custom experiment.yaml"
    config.write_text("experiment:\n  name: selected_yaml\ntraining:\n  batch_size: 3\n")
    if config_style == "flag":
        config_args = ["--config", str(config)]
    elif config_style == "relative_positional":
        config_args = [os.path.relpath(config, g2_config.PROJECT_ROOT)]
    else:
        config_args = [str(config)]
    result = subprocess.run(
        [
            "bash",
            str(g2_config.PROJECT_ROOT / "scripts/g2/train/train_pipeline.sh"),
            *config_args,
            "--dry-run",
        ],
        cwd=tmp_path,
        env={
            **os.environ,
            "HOME": str(tmp_path / "home"),
            "OPENPI_DATA_HOME": str(tmp_path / "cache"),
            "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "jax_cache"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"YAML: {config}" in result.stdout
    assert "name: selected_yaml" in result.stdout
    assert "batch_size: 3" in result.stdout
    assert "[dry-run] No data access" in result.stdout


def test_dataset_check_uses_cli_resolved_path_and_camera_selection(tmp_path):
    config = tmp_path / "head.yaml"
    config.write_text("data:\n  cameras: [head_color]\n")
    settings = resolve(["--config", str(config), "--data-root", str(tmp_path), "--data-path", "other/dataset"])
    meta = tmp_path / "other/dataset/meta"
    meta.mkdir(parents=True)
    features = {name: {} for name in ("state.pose", "action.pose", "observation.images.head_color")}
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "features": features, "fps": 30.0}))
    (meta / "episodes_stats.jsonl").touch()
    _check_dataset(settings)
    del features["action.pose"]
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "features": features, "fps": 30.0}))
    with pytest.raises(ValueError, match="action.pose"):
        _check_dataset(settings)


@pytest.mark.parametrize(("return_code", "expected"), [(0, 0), (130, 130), (-2, 130), (-15, 143)])
def test_normalize_child_status(return_code, expected):
    assert normalize_child_status(return_code) == expected


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("fps", 0.0),
        ("pose_frame", "world"),
        ("rotation", "quaternion"),
        ("action_supervision", "state"),
    ],
)
def test_dataset_contract_rejects_incompatible_declarations(tmp_path, field, value):
    settings = resolve(["--data-root", str(tmp_path)])
    meta = tmp_path / settings["data"]["path"] / "meta"
    meta.mkdir(parents=True)
    info = {
        "codebase_version": "v2.1",
        "fps": 30.0,
        "features": {
            name: {}
            for name in (
                "state.pose",
                "action.pose",
                "observation.images.head_color",
                "observation.images.hand_right_color",
            )
        },
        "wholebody_export": {"pose_frame": "base_link", "rotation": "rot6d", "action_supervision": "command"},
    }
    if field == "fps":
        info[field] = value
    else:
        info["wholebody_export"][field] = value
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes_stats.jsonl").touch()
    with pytest.raises(ValueError, match="match|must"):
        _check_dataset(settings)


@pytest.mark.parametrize("group", ["state", "action"])
def test_dynamic_parent_in_either_pose_group_requires_recorded_transform(tmp_path, group):
    config = tmp_path / "dynamic.yaml"
    config.write_text(
        yaml.safe_dump(
            {"policy": {group: {"pose": {"coordinates": {"parent_frame": "arm_base_link"}}}}}
        )
    )
    settings = resolve(["--config", str(config), "--data-root", str(tmp_path)])
    settings["data"]["cameras"] = ["head_color"]
    meta = tmp_path / settings["data"]["path"] / "meta"
    meta.mkdir(parents=True)
    features = {name: {} for name in ("state.pose", "action.pose", "observation.images.head_color")}
    info = {"codebase_version": "v2.1", "features": features, "fps": 30.0}
    (meta / "info.json").write_text(json.dumps(info))
    (meta / "episodes_stats.jsonl").touch()
    with pytest.raises(ValueError, match="state.arm_base"):
        _check_dataset(settings)
    features["state.arm_base"] = {"shape": [9]}
    (meta / "info.json").write_text(json.dumps(info))
    _check_dataset(settings)


@pytest.mark.parametrize(
    ("current_mode", "previous_mode", "previous_rank", "error"),
    [
        ("frozen", "full", 16, "finetuning modes"),
        ("full", "full", 0, None),
        ("lora", "lora", 4, "model settings"),
    ],
)
def test_resume_checks_freezing_and_only_active_lora_settings(
    tmp_path, current_mode, previous_mode, previous_rank, error
):
    config = tmp_path / "experiment.yaml"
    config.write_text(f"finetuning:\n  vision:\n    mode: {current_mode}\ncheckpoints:\n  resume: true\n")
    args = [
        "--config",
        str(config),
        "--checkpoint-base-dir",
        str(tmp_path / "checkpoints"),
        "--assets-base-dir",
        str(tmp_path / "assets"),
        "--skip-norm",
    ]
    settings = resolve(args)
    previous = copy.deepcopy(settings)
    previous["finetuning"]["vision"]["mode"] = previous_mode
    previous["finetuning"]["vision"]["lora"]["rank"] = previous_rank
    checkpoint = g2_config.checkpoint_dir(settings)
    checkpoint.mkdir(parents=True)
    write_resume_checkpoint(checkpoint, previous)
    norm = (
        g2_config.normalization_cache_dir(settings) / g2_config.asset_id(settings) / "norm_stats.json"
    )
    norm.parent.mkdir(parents=True)
    norm.write_text("{}")
    with (
        patch("train_pipeline._check_dataset"),
        patch("train_pipeline._run_command") as run,
        patch.dict(os.environ, {}, clear=True),
    ):
        if error:
            with pytest.raises(ValueError, match=error):
                main(args)
            run.assert_not_called()
        else:
            main(args)
            assert run.call_count == 1


def test_worker_snapshot_uses_public_tree_for_both_stages(tmp_path):
    captured = []

    def run(command, **kwargs):
        path = Path(command[command.index("--resolved-config") + 1])
        payload = g2_config.read_yaml(path)
        assert "schema_version" not in payload["settings"]
        assert payload["settings"]["policy"]["state"].keys() == {"joint", "pose", "gripper"}
        assert payload["settings"]["policy"]["action"].keys() == {"joint", "pose"}
        captured.append(g2_config.normalize_settings(payload["settings"]))

    with patch("train_pipeline._check_dataset"), patch("train_pipeline._run_command", side_effect=run):
        main(["--checkpoint-base-dir", str(tmp_path / "checkpoints"), "--assets-base-dir", str(tmp_path / "assets")])
    assert len(captured) == 2
    assert captured[0] == captured[1]


@pytest.mark.parametrize("override", [
    {"action": {"pose": {"delta": {"scope": "step"}}}},
    {"action": {"pose": {"coordinates": {"parent_frame": "arm_base_link"}}}},
])
def test_resume_rejects_changed_branch_semantics_before_launching_worker(tmp_path, override):
    base_cfg = tmp_path / "resume_base.yaml"
    base_cfg.write_text("checkpoints:\n  resume: true\n")
    args = [
        "--config",
        str(base_cfg),
        "--checkpoint-base-dir",
        str(tmp_path / "checkpoints"),
        "--assets-base-dir",
        str(tmp_path / "assets"),
        "--skip-norm",
    ]
    settings = resolve(args)
    root = g2_config.checkpoint_dir(settings)
    root.mkdir(parents=True)
    write_resume_checkpoint(root, settings)
    norm = (
        g2_config.normalization_cache_dir(settings) / g2_config.asset_id(settings) / "norm_stats.json"
    )
    norm.parent.mkdir(parents=True)
    norm.write_text("{}")
    with patch("train_pipeline._check_dataset"), patch("train_pipeline._run_command") as run:
        main(args)
        assert run.call_count == 1
    selected = tmp_path / "step.yaml"
    selected.write_text(yaml.safe_dump({"checkpoints": {"resume": True}, "policy": override}))
    with patch("train_pipeline._check_dataset"), patch("train_pipeline._run_command") as run:
        with pytest.raises(ValueError, match="policy semantics"):
            main([
                "--config",
                str(selected),
                "--checkpoint-base-dir",
                str(tmp_path / "checkpoints"),
                "--assets-base-dir",
                str(tmp_path / "assets"),
                "--skip-norm",
            ])
        run.assert_not_called()


@pytest.mark.parametrize("override", [
    {"state": {"joint": {"enabled": True}}},
    {"state": {"pose": {"coordinates": {"parent_frame": "arm_base_link"}}}},
])
def test_branch_changes_invalidate_normalization_cache(tmp_path, override):
    args = ["--assets-base-dir", str(tmp_path), "--norm", "auto"]
    settings = resolve(args)
    norm = g2_config.normalization_cache_dir(settings) / g2_config.asset_id(settings) / "norm_stats.json"
    norm.parent.mkdir(parents=True)
    norm.write_text("{}")
    norm.with_name("g2_norm_config.yaml").write_text(yaml.safe_dump(g2_config.normalization_signature(settings)))
    selected = tmp_path / "combined.yaml"
    selected.write_text(yaml.safe_dump({"policy": override}))
    for extra, expected in ((["--log-interval", "10"], "skip=True"), (["--config", str(selected)], "skip=False")):
        out = StringIO()
        with redirect_stdout(out):
            main([*args, *extra, "--dry-run"])
        assert expected in out.getvalue()


@pytest.fixture
def resume_experiment(tmp_path):
    settings = resolve(["--checkpoint-base-dir", str(tmp_path / "checkpoints"),
                        "--assets-base-dir", str(tmp_path / "assets")])
    root = g2_config.checkpoint_dir(settings)
    checkpoint = write_resume_checkpoint(root, settings)
    args = ["--resume-from", str(checkpoint.parent.parent)]
    return args, settings, checkpoint


def test_resume_force_uses_checkpoint_without_shared_stats(resume_experiment):
    args, settings, checkpoint = resume_experiment
    captured = []
    def run(command, **kwargs):
        assert command[-1] == "train"
        payload = g2_config.read_yaml(Path(command[command.index("--resolved-config") + 1]))
        assert payload["resume_checkpoint"] == str(checkpoint)
        assert payload["settings"]["training"]["lr_schedule"]["decay_steps"] == settings["training"]["num_train_steps"]
        captured.append(payload)
    with patch("train_pipeline._check_dataset"), patch("train_pipeline._run_command", side_effect=run):
        main([*args, "--steps", "60000"])
    assert len(captured) == 1
    assert captured[0]["settings"]["training"]["steps"] == 60000


@pytest.mark.parametrize("missing", ["configuration", "statistics", "complete checkpoint"])
def test_resume_missing_assets_never_launches(resume_experiment, missing):
    args, settings, checkpoint = resume_experiment
    target = {
        "configuration": checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG,
        "statistics": checkpoint / "assets" / g2_config.asset_id(settings) / "norm_stats.json",
        "complete checkpoint": checkpoint / "params/_METADATA",
    }[missing]
    target.unlink()
    with patch("train_pipeline._run_command") as run, pytest.raises(FileNotFoundError):
        main(args)
    run.assert_not_called()


@pytest.mark.parametrize(("overrides", "message"), [
    (["--batch-size", "2"], "batch_size"), (["--seed", "99"], "seed"),
    (["--peak-lr", "0.001"], "peak_lr"), (["--warmup-steps", "100"], "warmup_steps"),
    (["--decay-steps", "70000"], "decay_steps"),
    (["--", "--ema-decay", "0.9"], "optimizer/EMA"),
])
def test_resume_rejects_training_definition_changes(resume_experiment, overrides, message):
    args, _, _ = resume_experiment
    with patch("train_pipeline._run_command") as run, pytest.raises(ValueError, match=message):
        main([*args, *overrides])
    run.assert_not_called()


def test_resume_uses_latest_complete_checkpoint_and_pins_it(resume_experiment):
    from openpi.adapters.g2.resume import resolve_resume
    args, settings, checkpoint = resume_experiment
    newer = write_resume_checkpoint(checkpoint.parent, settings, step=1500)
    incomplete = write_resume_checkpoint(checkpoint.parent, settings, step=1600)
    (incomplete / "train_state/_METADATA").unlink()
    _, _, selected, _ = resolve_resume(settings, (), checkpoint.parent)
    assert selected == newer


def test_resume_loads_checkpoint_stats_not_shared_assets(resume_experiment):
    import numpy as np

    from openpi.adapters.g2.resume import resolve_resume
    from openpi.shared import normalize
    _, settings, checkpoint = resume_experiment
    shared = g2_config.normalization_cache_dir(settings) / g2_config.asset_id(settings)
    for path, mean in ((shared, 99.), (checkpoint / "assets" / g2_config.asset_id(settings), 1.)):
        normalize.save(path, {"state": normalize.NormStats(mean=np.array([mean]), std=np.array([1.]))})
    resolved, extra, selected, state_config = resolve_resume(settings, (), checkpoint.parent)
    cfg = g2_config.build_train_config(resolved, extra, resume_checkpoint=selected, resume_training=state_config)
    assert cfg.resume_step == 1400
    actual = cfg.data.create(cfg.assets_dirs, cfg.model).norm_stats
    assert actual["state"].mean.tolist() == [1.]
    assert normalize.load(shared)["state"].mean.tolist() == [99.]


def test_saved_snapshot_freezes_effective_schedule_and_optimizer(resume_experiment):
    _, settings, _ = resume_experiment
    settings["checkpoints"]["resume"] = False
    cfg = g2_config.build_train_config(settings, ("--optimizer.b1", "0.8"))
    saved = yaml.safe_load(cfg.checkpoint_assets[g2_config.CHECKPOINT_CONFIG])
    assert saved["settings"]["training"]["lr_schedule"]["decay_steps"] is None
    assert saved["training_state_config"]["lr_schedule"]["decay_steps"] == 50000
    assert saved["training_state_config"]["optimizer"]["b1"] == .8
    cfg2 = g2_config.build_train_config(settings, resume_training=saved["training_state_config"])
    assert cfg2.optimizer.b1 == .8


def test_run_resume_uses_saved_config_after_experiment_is_moved(resume_experiment):
    args, settings, checkpoint = resume_experiment
    run = checkpoint.parent.parent
    (run / g2_config.CHECKPOINT_CONFIG).write_text(yaml.safe_dump({
        "settings": g2_config.public_settings(settings), "extra_args": [],
    }))
    moved = run.with_name("renamed_experiment")
    run.rename(moved)
    with patch.object(g2_config, "load_settings", side_effect=AssertionError("must use saved config")):
        parsed, _ = _parse_argv(["--resume-from", str(moved), "--steps", "60000"])
        resolved = _resolve(parsed)
    from openpi.adapters.g2.resume import resolve_resume
    restored, _, selected, _ = resolve_resume(resolved, (), g2_config.checkpoint_dir(resolved))
    assert restored["experiment"]["name"] == "renamed_experiment"
    assert selected == moved / "checkpoints/1400"
    assert g2_config.build_train_config(restored).checkpoint_dir == moved / "checkpoints"
    assert restored["training"]["num_train_steps"] == 60000


def test_run_resume_ignores_newer_unsaved_configuration(resume_experiment):
    _, settings, checkpoint = resume_experiment
    run = checkpoint.parent.parent
    attempt = copy.deepcopy(settings)
    attempt["policy"]["action"]["pose"]["method"] = "se3"
    for directory in (run, checkpoint.parent):
        (directory / g2_config.CHECKPOINT_CONFIG).write_text(yaml.safe_dump({
            "settings": g2_config.public_settings(attempt), "extra_args": [],
        }))
    with patch.dict(os.environ, {}, clear=True):
        args, _ = _parse_argv(["--resume-from", str(run), "--steps", "60000"])
        resolved = _resolve(args)
    assert args.config == checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG
    assert resolved["policy"] == settings["policy"]


def test_worker_output_is_written_to_run_log(tmp_path, capsys):
    log = tmp_path / "train.log"
    _run_command(["-c", "import sys; print('training output'); print('training error', file=sys.stderr)"], log_path=log)
    contents = log.read_text()
    assert "training output" in contents
    assert "training error" in contents
    assert "training output" in capsys.readouterr().out


def test_worker_without_log_inherits_stdout_and_stderr(capfd):
    _run_command(["-c", "import sys; print('stdout'); print('stderr', file=sys.stderr)"])
    output = capfd.readouterr()
    assert output.out.strip() == "stdout"
    assert output.err.strip() == "stderr"


def test_text_console_preserves_split_utf8_output(tmp_path):
    log = tmp_path / "unicode.log"
    console = StringIO()
    script = "import os, time\nfor byte in '训练😺'.encode():\n os.write(1, bytes([byte])); time.sleep(0.01)"
    with patch("train_pipeline.sys.stdout", console):
        _run_command(["-c", script], log_path=log)
    assert console.getvalue() == "训练😺"
    assert log.read_text() == "训练😺"


def test_interactive_worker_keeps_tqdm_and_terminal_size_while_logging(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("CI", raising=False)
    master, slave = pty.openpty()
    output = BytesIO()
    terminal = SimpleNamespace(isatty=lambda: True, fileno=lambda: slave, buffer=output)
    log = tmp_path / "train.log"
    try:
        termios.tcsetwinsize(slave, (27, 101))
        command = ["-c", "\n".join([
            "import os, sys",
            "from tqdm_loggable.auto import INTERACTIVE_TQDM, tqdm",
            "assert sys.stdout.isatty() and sys.stderr.isatty()",
            "assert INTERACTIVE_TQDM",
            "assert os.get_terminal_size() == (101, 27)",
            "for _ in tqdm(range(3), mininterval=0): pass",
            "print('terminal worker complete')",
        ])]
        with patch("train_pipeline.sys.stdout", terminal):
            _run_command(command, log_path=log)
    finally:
        os.close(master)
        os.close(slave)
    contents = log.read_bytes()
    assert contents == output.getvalue()
    assert b"\r" in contents
    assert b"100%" in contents
    assert b"terminal worker complete" in contents
    assert b"Progress on:" not in contents


@pytest.mark.parametrize("interactive", [False, True])
def test_logging_preserves_worker_failure_and_signal_handlers(tmp_path, interactive):
    import signal

    handlers = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGWINCH)}
    output = BytesIO()
    terminal = SimpleNamespace(isatty=lambda: interactive, fileno=lambda: 1, buffer=output,
                               write=lambda text: output.write(text.encode()), flush=lambda: None)
    log = tmp_path / "failure.log"
    with patch("train_pipeline.sys.stdout", terminal), pytest.raises(subprocess.CalledProcessError) as error:
        _run_command(["-c", "print('worker failed', flush=True); raise SystemExit(7)"], log_path=log)
    assert error.value.returncode == 7
    assert "worker failed" in log.read_text()
    assert {s: signal.getsignal(s) for s in handlers} == handlers


def test_resume_rejects_already_completed_target(resume_experiment):
    args, _, _ = resume_experiment
    with pytest.raises(ValueError, match="must exceed checkpoint step"):
        main([*args, "--steps", "1400"])


def test_resume_preview_reads_checkpoint_but_not_dataset(resume_experiment):
    args, _, _ = resume_experiment
    with patch("train_pipeline._check_dataset") as data, patch("train_pipeline._run_command") as run:
        main([*args, "--dry-run"])
    data.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize(
    "legacy_args",
    [
        ["--run", "runs/demo"],
        ["--resume"],
        ["--no-resume"],
        ["--num-train-steps", "1000"],
        ["--learning-rate", "1e-5"],
        ["--project-name", "proj"],
        ["--params-path", "weights"],
    ],
)
def test_removed_legacy_cli_flags_are_rejected(legacy_args):
    with pytest.raises(SystemExit) as error:
        _parse_argv(legacy_args)
    assert error.value.code == 2


def test_resume_from_rejects_config_and_init_from_conflicts(resume_experiment, tmp_path):
    args, _, checkpoint = resume_experiment
    cfg = tmp_path / "other.yaml"
    cfg.write_text("training:\n  batch_size: 4\n")
    with pytest.raises(ValueError, match="cannot be combined with --config"):
        resolve([*args, "--config", str(cfg)])
    with pytest.raises(ValueError, match="cannot be combined with --init-from"):
        resolve([*args, "--init-from", str(checkpoint)])


def test_init_from_resolves_run_dir_step_dir_params_dir_and_uri(resume_experiment):
    _, _, checkpoint = resume_experiment
    run_dir = checkpoint.parent.parent
    expected = str((checkpoint / "params").resolve())
    for raw in (str(run_dir), str(checkpoint), str(checkpoint / "params")):
        settings = resolve(["--init-from", raw])
        assert settings["model"]["params_path"] == expected
        assert settings["checkpoints"]["resume"] is False
    uri = "gs://openpi-assets/checkpoints/pi05_base/params"
    assert resolve(["--init-from", uri])["model"]["params_path"] == uri


def test_interrupt_prints_copyable_resume_from_command(resume_experiment, capsys):
    _, _, checkpoint = resume_experiment
    run_dir = checkpoint.parent.parent
    with pytest.raises(SystemExit) as error:
        _run_command(["-c", "raise SystemExit(130)"], on_interrupt_run_dir=run_dir)
    assert error.value.code == 130
    stderr = capsys.readouterr().err
    assert "step 1400" in stderr
    assert f"bash scripts/g2/train/train_pipeline.sh --resume-from {run_dir}" in stderr


