"""Tests for G2 authoring config layers: local.yaml, dataset_preset/, policy_preset/, finetuning_preset/."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from openpi.adapters.g2 import config as g2_config
from openpi.adapters.g2.resume import resolve_resume


def test_all_shipped_train_configs_load_and_validate_without_local():
    configs = sorted(g2_config.TRAIN_CONFIG_DIR.glob("*.yaml"))
    assert [p.name for p in configs] == ["default.yaml", "mixed2.yaml", "umi.yaml"]
    for path in configs:
        settings, layers = g2_config.load_settings_with_layers(path, local_config=None)
        g2_config.validate_settings(settings)
        snapshot = g2_config.public_settings(settings)
        assert "preset" not in snapshot["data"]
        assert "repo_id" not in snapshot["data"]
        assert "preset" not in snapshot["policy"]
        assert isinstance(snapshot["finetuning"], dict)
        assert "preset" not in snapshot["finetuning"]
        assert layers["local"] is None


def test_shipped_mixed2_and_umi_configs_match_expected_semantics(tmp_path):
    mixed2 = g2_config.load_settings(g2_config.TRAIN_CONFIG_DIR / "mixed2.yaml", local_config=None)
    assert len(mixed2["data"]["sources"]) == 35
    assert mixed2["data"]["image_size"] == [224, 224]
    assert mixed2["data"]["cameras"] == ["hand_left_color", "hand_right_color"]
    assert g2_config.finetuning_modes(mixed2) == {"vision": "full", "language": "full", "action_expert": "full"}
    assert mixed2["policy"]["state"]["pose"]["coordinates"]["parent_frame"] == "arm_base_link"
    assert mixed2["policy"]["state"]["pose"]["delta"] is True
    assert mixed2["policy"]["state"]["pose"]["method"] == "se3"
    assert mixed2["policy"]["action"]["pose"]["method"] == "se3"
    assert mixed2["policy"]["action"]["pose"]["source"] == "state"
    assert mixed2["policy"]["timing"]["history_steps"] == 2

    umi = g2_config.load_settings(g2_config.TRAIN_CONFIG_DIR / "umi.yaml", local_config=None)
    assert umi["experiment"]["arm"] == "both"
    assert umi["data"]["path"] == "/mnt/sda/zijianwang/umi/exports/test_basket"
    assert umi["data"]["cameras"] == ["hand_left_color", "hand_right_color"]
    assert umi["policy"]["state"]["pose"]["coordinates"]["parent_frame"] == "base_link"
    assert umi["policy"]["state"]["pose"]["delta"] is True
    assert umi["policy"]["action"]["pose"]["method"] == "se3"
    assert umi["policy"]["timing"]["history_steps"] == 2

    override_exp = tmp_path / "ft_override.yaml"
    override_exp.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "finetuning": {
                        "preset": "vlm_lora_action_full",
                        "vision": {"lora": {"rank": 32}},
                        "language": {"mode": "frozen"},
                    }
                },
                "training": {"steps": 80000},
            }
        )
    )
    overridden = g2_config.load_settings(override_exp, local_config=None)
    assert overridden["finetuning"]["vision"]["mode"] == "lora"
    assert overridden["finetuning"]["vision"]["lora"]["rank"] == 32
    assert overridden["finetuning"]["vision"]["lora"]["alpha"] == 16.0
    assert overridden["finetuning"]["language"]["mode"] == "frozen"
    assert overridden["finetuning"]["action_expert"]["mode"] == "full"
    assert overridden["training"]["num_train_steps"] == 80000


def test_local_yaml_precedence_and_whitelist(tmp_path, monkeypatch):
    local = tmp_path / "local.yaml"
    local.write_text(
        yaml.safe_dump(
            {
                "runtime": {"gpus": [2, 3], "fsdp_devices": 2},
                "data": {"root": "/hdd/local_data"},
                "checkpoints": {"base_dir": "/hdd/local_runs", "assets_dir": "/hdd/local_norm"},
                "training": {"num_workers": 8},
                "logging": {"wandb": {"project": "local_proj"}},
            }
        )
    )
    exp = tmp_path / "exp.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "exp1", "arm": "both"},
                "data": {"preset": "layer3_mixed"},
                "training": {"batch_size": 32},
                "policy": {"preset": "armbase_ase3_sabs"},
            }
        )
    )
    settings, layers = g2_config.load_settings_with_layers(exp, local_config=local)
    assert Path(layers["local"]) == local.resolve()
    assert Path(layers["dataset_preset"]) == (g2_config.DATASET_PRESET_DIR / "layer3_mixed.yaml").resolve()
    assert Path(layers["policy_preset"]) == (g2_config.POLICY_PRESET_DIR / "armbase_ase3_sabs.yaml").resolve()
    assert Path(layers["finetuning_preset"]) == (
        g2_config.FINETUNING_PRESET_DIR / "vlm_lora_action_full.yaml"
    ).resolve()
    # local.yaml overrides default.yaml and survives dataset expansion without root
    assert settings["runtime"]["gpus"] == [2, 3]
    assert settings["training"]["fsdp_devices"] == 2
    assert settings["data"]["root"] == "/hdd/local_data"
    assert settings["checkpoints"]["base_dir"] == "/hdd/local_runs"
    assert settings["checkpoints"]["assets_dir"] == "/hdd/local_norm"
    assert settings["training"]["num_workers"] == 8
    assert settings["wandb"]["project"] == "local_proj"

    # Absolute data.path bypasses local.yaml data.root cleanly
    exp_override = tmp_path / "exp_override.yaml"
    exp_override.write_text(yaml.safe_dump({"data": {"path": "/custom/umi/basket"}}))
    overridden = g2_config.load_settings(exp_override, local_config=local)
    assert overridden["data"]["path"] == "/custom/umi/basket"
    assert g2_config.resolve_sources(overridden["data"], base_dir=g2_config.PROJECT_ROOT)[0]["path"] == "/custom/umi/basket"
    assert overridden["checkpoints"]["base_dir"] == "/hdd/local_runs"

    # CLI overrides experiment + local
    resolved = g2_config.resolve_settings(settings, {"checkpoint_base_dir": "/cli/runs", "fsdp_devices": 1})
    assert resolved["checkpoints"]["base_dir"] == "/cli/runs"
    assert resolved["training"]["fsdp_devices"] == 1

    # G2_LOCAL_CONFIG="" disables local.yaml
    monkeypatch.setenv("G2_LOCAL_CONFIG", "")
    isolated = g2_config.load_settings(exp)
    assert isolated["data"]["root"] == "./data"

    # local.yaml rejects experiment-only keys
    bad_local = tmp_path / "bad_local.yaml"
    bad_local.write_text(yaml.safe_dump({"training": {"batch_size": 64}}))
    with pytest.raises(ValueError, match="Unknown YAML field: local.training.batch_size"):
        g2_config.load_settings(exp, local_config=bad_local)


def test_policy_preset_replaces_default_branches_cleanly(tmp_path):
    exp = tmp_path / "joint_exp.yaml"
    exp.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "joint_run", "arm": "right"},
                "policy": {"preset": "base_ase3_sabs", "timing": {"history_steps": 2}},
            }
        )
    )
    settings = g2_config.load_settings(exp, local_config=None)
    g2_config.validate_settings(settings)
    assert settings["policy"]["state"]["joint"]["enabled"] is True
    assert settings["policy"]["state"]["pose"]["enabled"] is False
    assert settings["policy"]["action"]["joint"]["enabled"] is True
    assert settings["policy"]["action"]["pose"]["enabled"] is False
    assert settings["policy"]["timing"]["history_steps"] == 2


def test_all_policy_presets_and_finetuning_presets_are_valid(tmp_path):
    for preset_file in sorted(g2_config.POLICY_PRESET_DIR.glob("*.yaml")):
        exp = tmp_path / f"p_{preset_file.stem}.yaml"
        exp.write_text(yaml.safe_dump({"policy": {"preset": preset_file.stem}}))
        settings = g2_config.load_settings(exp, local_config=None)
        g2_config.validate_settings(settings)

    ft_files = sorted(g2_config.FINETUNING_PRESET_DIR.glob("*.yaml"))
    assert len(ft_files) >= 7
    for preset_file in ft_files:
        exp = tmp_path / f"ft_{preset_file.stem}.yaml"
        exp.write_text(yaml.safe_dump({"model": {"finetuning": preset_file.stem}}))
        settings, layers = g2_config.load_settings_with_layers(exp, local_config=None)
        g2_config.validate_settings(settings)
        assert Path(layers["finetuning_preset"]) == preset_file.resolve()

    native_low_mem_exp = tmp_path / "ft_native_low_mem.yaml"
    native_low_mem_exp.write_text(yaml.safe_dump({"model": {"finetuning": "vision_full_llm_action_lora"}}))
    native_low_mem_settings = g2_config.load_settings(native_low_mem_exp, local_config=None)
    native_low_mem_cfg = g2_config.build_train_config(native_low_mem_settings)
    assert native_low_mem_cfg.model.vision_lora is None
    assert native_low_mem_cfg.model.paligemma_variant == "gemma_2b_lora"
    assert native_low_mem_cfg.model.action_expert_variant == "gemma_300m_lora"
    assert native_low_mem_cfg.model.language_lora.rank == 16
    assert native_low_mem_cfg.model.action_expert_lora.rank == 32
    assert native_low_mem_cfg.ema_decay is None

    custom_ft = tmp_path / "custom_ft.yaml"
    custom_ft.write_text(
        yaml.safe_dump(
            {
                "vision": {"mode": "frozen"},
                "language": {"mode": "lora", "lora": {"rank": 8, "alpha": 8.0, "targets": ["attention"], "rslora": True}},
                "action_expert": {"mode": "full"},
            }
        )
    )
    custom_exp = tmp_path / "exp_custom_ft.yaml"
    custom_exp.write_text(
        yaml.safe_dump({"model": {"finetuning": {"preset": "./custom_ft.yaml", "language": {"lora": {"rank": 24}}}}})
    )
    custom_settings, custom_layers = g2_config.load_settings_with_layers(custom_exp, local_config=None)
    g2_config.validate_settings(custom_settings)
    assert Path(custom_layers["finetuning_preset"]) == custom_ft.resolve()
    assert custom_settings["finetuning"]["vision"]["mode"] == "frozen"
    assert custom_settings["finetuning"]["language"]["lora"] == {
        "rank": 24,
        "alpha": 8.0,
        "targets": ["attention"],
        "rslora": True,
    }
    assert custom_settings["finetuning"]["action_expert"]["mode"] == "full"

    bad_ft = tmp_path / "ft_bad.yaml"
    bad_ft.write_text(yaml.safe_dump({"finetuning": "nonexistent"}))
    with pytest.raises(FileNotFoundError, match="Unknown finetuning preset"):
        g2_config.load_settings(bad_ft, local_config=None)

    for bad_name, bad_payload, match in (
        ("nested", {"preset": "all_full", "vision": {"mode": "full"}}, "Nested finetuning.preset"),
        ("missing_mod", {"vision": {"mode": "full"}, "language": {"mode": "full"}}, "missing modules"),
        (
            "unknown_key",
            {"vision": {"mode": "full"}, "language": {"mode": "full"}, "action_expert": {"mode": "full"}, "extra": {}},
            "Unknown YAML field",
        ),
    ):
        bad_preset = tmp_path / f"bad_{bad_name}.yaml"
        bad_preset.write_text(yaml.safe_dump(bad_payload))
        bad_exp = tmp_path / f"exp_{bad_name}.yaml"
        bad_exp.write_text(yaml.safe_dump({"model": {"finetuning": f"./{bad_preset.name}"}}))
        with pytest.raises(ValueError, match=match):
            g2_config.load_settings(bad_exp, local_config=None)


def test_all_dataset_presets_and_validation(tmp_path):
    ds_files = sorted(g2_config.DATASET_PRESET_DIR.glob("*.yaml"))
    assert len(ds_files) >= 2
    for preset_file in ds_files:
        exp = tmp_path / f"ds_{preset_file.stem}.yaml"
        exp.write_text(yaml.safe_dump({"data": {"preset": preset_file.stem}}))
        settings, layers = g2_config.load_settings_with_layers(exp, local_config=None)
        g2_config.validate_settings(settings)
        assert Path(layers["dataset_preset"]) == preset_file.resolve()

    for extra in ({"path": "a/b"}, {"sources": ["a/b"]}):
        exp = tmp_path / "conflict.yaml"
        exp.write_text(yaml.safe_dump({"data": {"preset": "layer3_mixed", **extra}}))
        with pytest.raises(ValueError, match="cannot be combined"):
            g2_config.load_settings(exp, local_config=None)

    for bad_name, bad_payload, match in (
        ("nested", {"preset": "layer3_mixed", "sources": ["a/b"]}, "Nested data.preset"),
        ("image_size", {"sources": ["a/b"], "image_size": [224, 224]}, "Unknown dataset preset field"),
    ):
        bad_preset = tmp_path / f"bad_ds_{bad_name}.yaml"
        bad_preset.write_text(yaml.safe_dump(bad_payload))
        bad_exp = tmp_path / f"exp_ds_{bad_name}.yaml"
        bad_exp.write_text(yaml.safe_dump({"data": {"preset": f"./{bad_preset.name}"}}))
        with pytest.raises(ValueError, match=match):
            g2_config.load_settings(bad_exp, local_config=None)


def test_legacy_v8_checkpoint_snapshot_still_resumes_and_normalizes(tmp_path):
    settings = g2_config.load_settings(g2_config.DEFAULT_CONFIG, local_config=None)
    legacy_snapshot = g2_config.public_settings(settings)
    legacy_snapshot["schema_version"] = 8
    legacy_snapshot["backend"] = "openpi"
    legacy_snapshot.get("resolved", {}).pop("input_layout", None)

    restored = g2_config.normalize_settings(legacy_snapshot)
    assert restored["model"]["input_layout"] == "legacy"

    ckpt = tmp_path / "checkpoints/1000"
    for name in ("params", "train_state", "assets"):
        (ckpt / name).mkdir(parents=True)
    (ckpt / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 1}))
    (ckpt / "params/_METADATA").write_text("{}")
    (ckpt / "train_state/_METADATA").write_text("{}")
    (ckpt / "assets" / g2_config.CHECKPOINT_CONFIG).write_text(
        yaml.safe_dump({"settings": legacy_snapshot, "extra_args": []})
    )
    norm_file = ckpt / "assets" / g2_config.asset_id(restored) / "norm_stats.json"
    norm_file.parent.mkdir(parents=True)
    norm_file.write_text("{}")

    resume_settings = g2_config.resolve_settings(settings, {"resume": True, "num_train_steps": 60000})
    resolved, _, selected, _ = resolve_resume(resume_settings, (), ckpt.parent)
    assert selected == ckpt
    assert resolved["model"]["input_layout"] == "legacy"
    assert resolved["training"]["num_train_steps"] == 60000


def test_compact_five_section_fields_and_duplicate_conflict_rejection(tmp_path):
    compact = tmp_path / "compact.yaml"
    compact.write_text(
        yaml.safe_dump(
            {
                "experiment": {"name": "compact_run", "arm": "both"},
                "data": {"preset": "layer3_mixed", "normalization": {"mode": "force", "max_frames": 256}},
                "policy": {"preset": "armbase_ase3_sabs"},
                "model": {"finetuning": "action_full"},
                "training": {"batch_size": 16, "steps": 4000, "save_interval": 500, "keep_period": 1000, "log_interval": 25},
            }
        )
    )
    settings, layers = g2_config.load_settings_with_layers(compact, local_config=None)
    g2_config.validate_settings(settings)
    assert Path(layers["dataset_preset"]) == (g2_config.DATASET_PRESET_DIR / "layer3_mixed.yaml").resolve()
    assert Path(layers["finetuning_preset"]) == (g2_config.FINETUNING_PRESET_DIR / "action_full.yaml").resolve()
    assert "normalization" not in settings["data"]
    assert settings["normalization"] == {"mode": "force", "max_frames": 256}
    assert g2_config.finetuning_modes(settings) == {
        "vision": "frozen",
        "language": "frozen",
        "action_expert": "full",
    }
    assert settings["training"]["save_interval"] == 500
    assert settings["training"]["keep_period"] == 1000
    assert settings["training"]["log_interval"] == 25

    for conflicting in (
        {"model": {"finetuning": "all_full"}, "finetuning": "vlm_lora_action_full"},
        {"training": {"save_interval": 500}, "checkpoints": {"save_interval": 1000}},
        {"training": {"log_interval": 20}, "logging": {"log_interval": 50}},
        {"data": {"normalization": {"mode": "force"}}, "normalization": {"mode": "auto"}},
    ):
        bad = tmp_path / "conflict_compact.yaml"
        bad.write_text(yaml.safe_dump(conflicting))
        with pytest.raises(ValueError, match="not both"):
            g2_config.load_settings(bad, local_config=None)
