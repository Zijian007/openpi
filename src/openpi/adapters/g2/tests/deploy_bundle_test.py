"""Tests for G2 deployment bundle export, schema validation, and decoupled inference loading."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import yaml

from openpi.adapters.g2 import bundle as g2_bundle
from openpi.adapters.g2 import config as g2_config
from openpi.adapters.g2 import policy as g2_policy
from openpi.models import model as model_lib
from openpi.models import pi0_config
from openpi.models import tokenizer as tokenizer_lib
from openpi.policies import policy as policy_lib
from openpi.shared import normalize


def _make_norm_stats(state_dim: int, action_dim: int) -> dict[str, normalize.NormStats]:
    return {
        "state": normalize.NormStats(
            mean=np.zeros(state_dim, dtype=np.float32),
            std=np.ones(state_dim, dtype=np.float32),
            q01=-np.ones(state_dim, dtype=np.float32),
            q99=np.ones(state_dim, dtype=np.float32),
        ),
        "actions": normalize.NormStats(
            mean=np.zeros(action_dim, dtype=np.float32),
            std=np.ones(action_dim, dtype=np.float32),
            q01=-np.ones(action_dim, dtype=np.float32),
            q99=np.ones(action_dim, dtype=np.float32),
        ),
    }


def _create_fake_training_checkpoint(
    run_dir: Path,
    *,
    step: int = 30000,
    arm: str = "right",
    cameras: list[str] | None = None,
    history_steps: int = 2,
    committed: bool = True,
) -> tuple[Path, dict]:
    settings = g2_config.resolve_settings(
        g2_config.load_settings(),
        {
            "exp_name": run_dir.name,
            "arm": arm,
            "data_path": "/nonexistent/train/machine/dataset/umi_task",
        },
    )
    settings["data"]["cameras"] = cameras if cameras is not None else ["hand_right_color"]
    settings["policy"]["timing"]["history_steps"] = history_steps
    settings["model"]["discrete_state_input"] = True
    settings["finetuning"]["vision"]["mode"] = "lora"
    settings["finetuning"]["language"]["mode"] = "lora"
    settings["finetuning"]["action_expert"]["mode"] = "full"

    train_cfg = g2_config.build_train_config(settings)
    asset_id = train_cfg.data.assets.asset_id
    ckpt_dir = run_dir / "checkpoints" / str(step)
    (ckpt_dir / "params").mkdir(parents=True)
    (ckpt_dir / "params" / "_METADATA").write_text('{"params": true}')
    (ckpt_dir / "params" / "weights.bin").write_bytes(b"fake-weights-payload")

    (ckpt_dir / "train_state").mkdir(parents=True)
    (ckpt_dir / "train_state" / "_METADATA").write_text('{"optimizer": true}')
    (ckpt_dir / "train_state" / "opt.bin").write_bytes(b"optimizer-state-should-not-be-exported")

    if committed:
        (ckpt_dir / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 123456789}))
    else:
        (ckpt_dir / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 0}))

    assets_dir = ckpt_dir / "assets"
    assets_dir.mkdir(parents=True)
    (assets_dir / g2_config.CHECKPOINT_CONFIG).write_text(train_cfg.checkpoint_assets[g2_config.CHECKPOINT_CONFIG])

    state_dim = g2_config.state_dimension(settings)
    action_dim = 10 if arm != "both" else 20
    normalize.save(assets_dir / asset_id, _make_norm_stats(state_dim, action_dim))
    return ckpt_dir, settings


def test_export_deploy_bundle_strips_training_state_and_fields(tmp_path):
    run_dir = tmp_path / "runs" / "20261210_g2_umi_test"
    ckpt_dir, _ = _create_fake_training_checkpoint(run_dir, step=30000)
    fake_tok = tmp_path / "paligemma_tokenizer.model"
    fake_tok.write_bytes(b"fake-sentencepiece-model")

    resolved = g2_bundle.resolve_checkpoint_for_export(run=run_dir)
    assert resolved == ckpt_dir.resolve()

    result = g2_bundle.export_deploy_bundle(resolved, tokenizer_source=fake_tok)
    expected_out = (run_dir / "exports" / "step_30000").resolve()
    assert result.output_dir == expected_out
    assert result.tokenizer_included is True
    assert result.skipped_train_state_bytes > 0

    assert (expected_out / g2_bundle.MANIFEST_FILENAME).is_file()
    assert (expected_out / g2_bundle.NORM_STATS_FILENAME).is_file()
    assert (expected_out / "params" / "weights.bin").read_bytes() == b"fake-weights-payload"
    assert (expected_out / g2_bundle.TOKENIZER_RELPATH).read_bytes() == b"fake-sentencepiece-model"
    assert not (expected_out / "train_state").exists()
    assert not (expected_out / "assets").exists()

    raw_manifest = yaml.safe_load((expected_out / g2_bundle.MANIFEST_FILENAME).read_text())
    assert raw_manifest["format"] == g2_bundle.BUNDLE_FORMAT
    assert raw_manifest["arm"] == "right"
    assert raw_manifest["cameras"] == ["hand_right_color"]
    assert raw_manifest["image_size"] == [224, 224]
    assert raw_manifest["tokenizer"] == g2_bundle.TOKENIZER_RELPATH
    assert raw_manifest["model"]["finetuning"]["vision"]["mode"] == "lora"
    assert "lora" in raw_manifest["model"]["finetuning"]["vision"]
    assert raw_manifest["model"]["finetuning"]["action_expert"] == {"mode": "full"}
    assert raw_manifest["provenance"]["experiment_name"] == "20261210_g2_umi_test"
    assert raw_manifest["provenance"]["step"] == 30000

    # Ensure zero training-side leakage in manifest text.
    manifest_text = (expected_out / g2_bundle.MANIFEST_FILENAME).read_text()
    for forbidden in ("/nonexistent/train/machine", "lr_schedule", "batch_size", "wandb", "asset_id", "extra_args"):
        assert forbidden not in manifest_text


def test_export_overwrite_protection_and_uncommitted_rejection(tmp_path):
    run_dir = tmp_path / "runs" / "exp_guard"
    ckpt_committed, _ = _create_fake_training_checkpoint(run_dir, step=10000, committed=True)
    ckpt_uncommitted, _ = _create_fake_training_checkpoint(run_dir, step=20000, committed=False)
    fake_tok = tmp_path / "tok.model"
    fake_tok.write_bytes(b"tok")

    # --run skips uncommitted 20000 and picks committed 10000
    assert g2_bundle.resolve_checkpoint_for_export(run=run_dir) == ckpt_committed.resolve()
    # explicit uncommitted checkpoint is rejected
    with pytest.raises(ValueError, match="not committed"):
        g2_bundle.resolve_checkpoint_for_export(checkpoint=ckpt_uncommitted)

    out_dir = tmp_path / "custom_export"
    g2_bundle.export_deploy_bundle(ckpt_committed, out_dir, tokenizer_source=fake_tok)
    with pytest.raises(FileExistsError, match="--overwrite"):
        g2_bundle.export_deploy_bundle(ckpt_committed, out_dir, tokenizer_source=fake_tok)

    # Overwrite succeeds cleanly
    result = g2_bundle.export_deploy_bundle(
        ckpt_committed, out_dir, overwrite=True, include_tokenizer=False
    )
    assert not result.tokenizer_included
    assert not (out_dir / g2_bundle.TOKENIZER_RELPATH).exists()
    assert g2_bundle.read_manifest(out_dir)["tokenizer"] is None


def test_bundle_loads_completely_decoupled_from_train_config_and_original_run(tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "decoupled_exp"
    ckpt_dir, settings = _create_fake_training_checkpoint(run_dir, step=15000, arm="right", history_steps=2)
    fake_tok = tmp_path / "tok.model"
    fake_tok.write_bytes(b"fake-tok")

    bundle_dir = tmp_path / "portable_bundle"
    g2_bundle.export_deploy_bundle(ckpt_dir, bundle_dir, tokenizer_source=fake_tok)

    # Delete the entire original training run directory to prove portability.
    shutil.rmtree(run_dir)

    # Hard-forbid calling build_train_config or download.maybe_download during bundle loading.
    def fail_build_train_config(*args, **kwargs):
        raise AssertionError("Bundle loader must not call build_train_config()")

    monkeypatch.setattr(g2_config, "build_train_config", fail_build_train_config)

    seen_model_configs = []
    seen_tokenizer_paths = []
    captured_policy_kwargs = {}

    def fake_load(model_cfg, params):
        seen_model_configs.append(model_cfg)
        return types.SimpleNamespace(action_dim=model_cfg.action_dim, action_horizon=model_cfg.action_horizon)

    class FakeTokenizer:
        def __init__(self, max_len=48, tokenizer_path=None):
            seen_tokenizer_paths.append((max_len, tokenizer_path))

        def tokenize(self, prompt, state=None):
            return np.zeros(8, dtype=np.int32), np.ones(8, dtype=bool)

    def fake_policy_cls(model, **kwargs):
        captured_policy_kwargs.update(kwargs)
        return types.SimpleNamespace(metadata=kwargs["metadata"], infer=lambda obs: {"actions": np.zeros((50, 10))})

    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: {"ok": True})
    monkeypatch.setattr(pi0_config.Pi0Config, "load", fake_load)
    monkeypatch.setattr(tokenizer_lib, "PaligemmaTokenizer", FakeTokenizer)
    monkeypatch.setattr(policy_lib, "Policy", fake_policy_cls)

    loaded = g2_policy.create_trained_policy(bundle_dir)
    assert len(seen_model_configs) == 1
    assert seen_tokenizer_paths == [
        (seen_model_configs[0].max_token_len, bundle_dir / g2_bundle.TOKENIZER_RELPATH)
    ]
    assert loaded.metadata["arm"] == "right"
    assert loaded.metadata["required_cameras"] == ["hand_right_color"]
    assert loaded.metadata["action_dim"] == 20
    assert loaded.metadata["model_action_dim"] == 10
    assert loaded.metadata["action_horizon"] == 50
    assert loaded.metadata["policy_contract"] == settings["policy"]


def test_bundle_and_legacy_checkpoint_produce_identical_config_metadata_and_transforms(tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "parity_exp"
    ckpt_dir, _ = _create_fake_training_checkpoint(
        run_dir, step=5000, arm="right", cameras=["hand_right_color"], history_steps=2
    )
    fake_tok = tmp_path / "tok.model"
    fake_tok.write_bytes(b"fake-tok")
    bundle_dir = tmp_path / "bundle_parity"
    g2_bundle.export_deploy_bundle(ckpt_dir, bundle_dir, tokenizer_source=fake_tok)

    class DeterministicTokenizer:
        def __init__(self, max_len=48, tokenizer_path=None):
            self.max_len = max_len
            self.tokenizer_path = tokenizer_path

        def tokenize(self, prompt, state=None):
            tokens = np.full(self.max_len, len(prompt), dtype=np.int32)
            if state is not None:
                tokens[0] = int(np.round(float(state[0]) * 100))
            return tokens, np.ones(self.max_len, dtype=bool)

    recorded = []

    def fake_load(model_cfg, params):
        recorded.append({"model_cfg": model_cfg})
        return types.SimpleNamespace(action_dim=model_cfg.action_dim, action_horizon=model_cfg.action_horizon)

    def fake_policy_cls(model, **kwargs):
        recorded[-1]["policy_kwargs"] = kwargs
        return types.SimpleNamespace(metadata=kwargs["metadata"], kwargs=kwargs)

    from openpi.training import config as native_config

    monkeypatch.setattr(model_lib, "restore_params", lambda *args, **kwargs: {})
    monkeypatch.setattr(pi0_config.Pi0Config, "load", fake_load)
    monkeypatch.setattr(tokenizer_lib, "PaligemmaTokenizer", DeterministicTokenizer)
    monkeypatch.setattr(native_config._tokenizer, "PaligemmaTokenizer", DeterministicTokenizer)  # noqa: SLF001
    monkeypatch.setattr(policy_lib, "Policy", fake_policy_cls)

    legacy_policy = g2_policy.create_trained_policy(ckpt_dir, default_prompt="pick cup")
    bundle_policy = g2_policy.create_trained_policy(bundle_dir, default_prompt="pick cup")

    assert len(recorded) == 2
    assert recorded[0]["model_cfg"] == recorded[1]["model_cfg"]
    assert legacy_policy.metadata == bundle_policy.metadata

    # Verify input and output transform pipelines produce bit-identical outputs.
    from openpi import transforms as native_transforms

    legacy_in = native_transforms.compose(recorded[0]["policy_kwargs"]["transforms"])
    bundle_in = native_transforms.compose(recorded[1]["policy_kwargs"]["transforms"])
    legacy_out = native_transforms.compose(recorded[0]["policy_kwargs"]["output_transforms"])
    bundle_out = native_transforms.compose(recorded[1]["policy_kwargs"]["output_transforms"])

    pose = np.zeros(20, dtype=np.float32)
    pose[3:10] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5]
    pose[13:20] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.2]
    obs = {
        "observation/state": pose.copy(),
        "observation/pose": pose.copy(),
        "observation/pose_history": np.stack([pose, pose]),
        "observation/wrist_image_right": np.full((2, 224, 224, 3), 127, dtype=np.uint8),
        "prompt": "pick cup",
    }

    out_legacy = legacy_in(copy.deepcopy(obs))
    out_bundle = bundle_in(copy.deepcopy(obs))
    assert out_legacy.keys() == out_bundle.keys()
    for key in out_legacy:
        if isinstance(out_legacy[key], dict):
            for subkey in out_legacy[key]:
                np.testing.assert_array_equal(out_legacy[key][subkey], out_bundle[key][subkey])
        else:
            np.testing.assert_array_equal(out_legacy[key], out_bundle[key])

    fake_model_actions = {
        "state": out_legacy["state"].copy(),
        "actions": np.linspace(-0.5, 0.5, 50 * 32, dtype=np.float32).reshape(50, 32),
    }
    dec_legacy = legacy_out(copy.deepcopy(fake_model_actions))
    dec_bundle = bundle_out(copy.deepcopy(fake_model_actions))
    np.testing.assert_allclose(dec_legacy["actions"], dec_bundle["actions"])


def test_paligemma_tokenizer_loads_offline_from_local_path(monkeypatch):
    cached = Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model"
    if not cached.is_file():
        pytest.skip("Local cached paligemma_tokenizer.model not present on test host")

    def forbid_download(*args, **kwargs):
        raise AssertionError("Should not attempt network/cache download when tokenizer_path is given")

    monkeypatch.setattr(tokenizer_lib.download, "maybe_download", forbid_download)
    tok = tokenizer_lib.PaligemmaTokenizer(max_len=32, tokenizer_path=cached)
    tokens, mask = tok.tokenize("pick up the bottle", state=np.zeros(10, dtype=np.float32))
    assert tokens.shape == (32,)
    assert mask.shape == (32,)
    assert mask.any()

    with pytest.raises(FileNotFoundError):
        tokenizer_lib.PaligemmaTokenizer(max_len=32, tokenizer_path=cached.with_name("missing.model"))


def test_export_shell_wrapper_invokes_cli_without_resync(tmp_path):
    deploy_dir = g2_config.PROJECT_ROOT / "scripts/g2/deploy"
    root = tmp_path / "project"
    entry = root / "scripts/g2/deploy/export_checkpoint.sh"
    entry.parent.mkdir(parents=True)
    entry.write_text((deploy_dir / "export_checkpoint.sh").read_text())
    (root / "scripts/g2/_env.sh").write_text(f'G2_OPENPI_PROJECT_ROOT="{root}"\n')

    binary = tmp_path / "bin"
    binary.mkdir()
    uv = binary / "uv"
    uv.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "assert 'VIRTUAL_ENV' not in os.environ\n"
        "print('LAUNCH=' + json.dumps(sys.argv[1:]))\n"
    )
    uv.chmod(0o755)

    result = subprocess.run(
        ["bash", str(entry), "--run", "runs/demo", "--overwrite"],
        cwd=root,
        env={**os.environ, "PATH": f"{binary}:{os.environ['PATH']}", "VIRTUAL_ENV": "/other/venv"},
        capture_output=True,
        text=True,
        check=True,
    )
    command = json.loads(
        next(line.removeprefix("LAUNCH=") for line in result.stdout.splitlines() if line.startswith("LAUNCH="))
    )
    assert command == [
        "run",
        "--no-sync",
        "--extra",
        "g2",
        "scripts/g2/deploy/export_checkpoint.py",
        "--run",
        "runs/demo",
        "--overwrite",
    ]


def _load_export_cli_module():
    import importlib.util

    path = g2_config.PROJECT_ROOT / "scripts/g2/deploy/export_checkpoint.py"
    spec = importlib.util.spec_from_file_location("g2_export_checkpoint_cli", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_export_remote_target_resolution_and_overrides(tmp_path):
    cli = _load_export_cli_module()
    cfg = tmp_path / "remote.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "auto_push": False,
                "user": "deploy",
                "host": "gpu.example.com",
                "port": 2222,
                "path": "/srv/exports",
            }
        )
    )

    parser = cli.build_parser()
    assert cli._resolve_remote_target(parser.parse_args(["--run", "r", "--remote-config", str(cfg)])) is None
    assert (
        cli._resolve_remote_target(
            parser.parse_args(["--run", "r", "--remote-config", str(cfg), "--remote-host", "10.0.0.5", "--no-push"])
        )
        is None
    )

    resolved = cli._resolve_remote_target(
        parser.parse_args(["--run", "r", "--remote-config", str(cfg), "--push", "--remote-host", "10.0.0.5"])
    )
    assert resolved == {"user": "deploy", "host": "10.0.0.5", "port": 2222, "path": "/srv/exports"}

    bad_cfg = tmp_path / "bad_remote.yaml"
    bad_cfg.write_text(yaml.safe_dump({"auto_push": True, "user": "deploy"}))
    with pytest.raises(ValueError, match="Remote push requires host, path"):
        cli._resolve_remote_target(parser.parse_args(["--run", "r", "--remote-config", str(bad_cfg)]))


def test_export_push_bundle_runs_ssh_mkdir_and_rsync(tmp_path, monkeypatch):
    cli = _load_export_cli_module()
    bundle_dir = tmp_path / "runs/my_exp/exports/step_2000"
    bundle_dir.mkdir(parents=True)
    ckpt_dir = tmp_path / "runs/my_exp/checkpoints/2000"
    ckpt_dir.mkdir(parents=True)

    calls = []
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/rsync" if name == "rsync" else None)
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, check=True: calls.append((cmd, check)))

    bundle_name = cli._remote_bundle_name(bundle_dir, ckpt_dir, custom_output=None)
    assert bundle_name == "my_exp_step_2000"
    remote_dir = cli._push_bundle(
        bundle_dir,
        {"user": "zijianwang", "host": "192.168.1.10", "port": 22, "path": "/data/exports/"},
        bundle_name,
    )
    assert remote_dir == "/data/exports/my_exp_step_2000"
    assert calls == [
        (["ssh", "-p", "22", "zijianwang@192.168.1.10", "mkdir -p /data/exports/my_exp_step_2000"], True),
        (
            [
                "rsync",
                "-avh",
                "--progress",
                "--delete",
                "-e",
                "ssh -p 22",
                f"{bundle_dir}/",
                "zijianwang@192.168.1.10:/data/exports/my_exp_step_2000/",
            ],
            True,
        ),
    ]


def test_find_norm_stats_rejects_silent_fallback_when_explicit_asset_id_missing(tmp_path):
    assets_dir = tmp_path / "assets"
    other = assets_dir / "other_asset_id"
    other.mkdir(parents=True)
    (other / g2_bundle.NORM_STATS_FILENAME).write_text("{}")

    with pytest.raises(FileNotFoundError, match="expected_id"):
        g2_bundle._find_norm_stats_file(assets_dir, asset_id="expected_id")  # noqa: SLF001

    # Unspecified asset_id (legacy checkpoint) still resolves unique file.
    assert g2_bundle._find_norm_stats_file(assets_dir, asset_id=None) == other / g2_bundle.NORM_STATS_FILENAME  # noqa: SLF001


def test_missing_declared_bundle_tokenizer_fails_fast(tmp_path):
    run_dir = tmp_path / "runs" / "tok_guard"
    ckpt_dir, _ = _create_fake_training_checkpoint(run_dir, step=1000)
    fake_tok = tmp_path / "tok.model"
    fake_tok.write_bytes(b"tok")
    bundle_dir = tmp_path / "bundle_tok"
    g2_bundle.export_deploy_bundle(ckpt_dir, bundle_dir, tokenizer_source=fake_tok)
    (bundle_dir / g2_bundle.TOKENIZER_RELPATH).unlink()

    manifest = g2_bundle.read_manifest(bundle_dir)
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        g2_policy._resolve_bundle_tokenizer_path(bundle_dir, manifest)  # noqa: SLF001


def test_pi05_rejects_discrete_state_input_false_when_state_branches_enabled(tmp_path):
    run_dir = tmp_path / "runs" / "state_guard"
    ckpt_dir, _ = _create_fake_training_checkpoint(run_dir, step=1000, arm="right", history_steps=1)
    manifest = g2_bundle.build_manifest_from_checkpoint(ckpt_dir, include_tokenizer=False)
    manifest["model"]["discrete_state_input"] = False
    with pytest.raises(ValueError, match="discrete_state_input must be true"):
        g2_bundle.validate_manifest(manifest)

    bad_yaml = tmp_path / "bad_pi05_state.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "bad_state", "arm": "right"},
                "policy": {"preset": "base_ase3_sgrip"},
                "model": {"discrete_state_input": False},
                "data": {"path": "vr/demo"},
            }
        )
    )
    with pytest.raises(ValueError, match="discrete_state_input: true"):
        g2_config.resolve_settings(g2_config.load_settings(bad_yaml, local_config=None), {})
