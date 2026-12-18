import copy
import importlib.util
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from openpi import transforms
from openpi.adapters.g2 import config as g2_config
from openpi.adapters.g2.data import DatasetFactory
from openpi.adapters.g2.data import G2Dataset
from openpi.adapters.g2.data import RepackG2
from openpi.adapters.g2.mixture import prepare_mixture
from openpi.adapters.g2.resume import resolve_resume
from openpi.adapters.g2.tests.dataset_test import RecordedDataset
from openpi.adapters.g2.transforms import G2Inputs
from openpi.training.config import DataConfig


def settings_for(tmp_path):
    settings = g2_config.resolve_settings(g2_config.load_settings(), {"resume": False})
    settings["data"] = {
        "root": str(tmp_path),
        "cameras": ["head_color"],
        "image_size": [224, 224],
        "sources": [{"path": "a", "weight": 3}, {"path": "b", "weight": 1}],
    }
    settings["policy"]["timing"].update(sample_hz=4, action_horizon=3)
    for name in ("a", "b"):
        meta = tmp_path / name / "meta"
        meta.mkdir(parents=True)
        (meta / "info.json").write_text(
            json.dumps(
                {
                    "codebase_version": "v2.1",
                    "fps": 4,
                    "features": {
                        "state.pose": {"shape": [20]},
                        "action.pose": {"shape": [20]},
                        "observation.images.head_color": {"shape": [3, 8, 8]},
                    },
                }
            )
        )
        (meta / "episodes.jsonl").write_text("\n".join(json.dumps({"episode_index": i, "length": 4}) for i in range(2)))
        (meta / "episodes_stats.jsonl").write_text("")
    prepare_mixture(settings, base_dir=tmp_path)
    return settings


def test_sources_override_default_selection_and_reject_cli_paths(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("data:\n  sources:\n    - a\n    - b\n  image_size: [224, 224]\n")
    settings = g2_config.load_settings(path)
    assert "path" not in settings["data"]
    assert "repo_id" not in settings["data"]
    assert settings["data"]["root"] == "./data"
    g2_config.validate_settings(settings)
    for flag in ("data_path", "data_root"):
        with pytest.raises(ValueError, match="YAML"):
            g2_config.resolve_settings(settings, {flag: "other"})
    settings["data"]["image_size"] = [480, 640]
    with pytest.raises(ValueError, match="224"):
        g2_config.validate_settings(settings)


def test_mixture_asset_survives_without_training_data(tmp_path, monkeypatch):
    settings = settings_for(tmp_path)
    expected = settings["mixture"]["asset_id"]
    assert settings["mixture"]["proportions"] == [0.75, 0.25]
    assert expected.startswith("mix-")
    config = g2_config.build_train_config(settings)
    payload = yaml.safe_load(config.checkpoint_assets[g2_config.CHECKPOINT_CONFIG])
    for name in ("a", "b"):
        (tmp_path / name).rename(tmp_path / (name + "-hidden"))
    restored = g2_config.build_train_config(g2_config.normalize_settings(payload["settings"]))
    assert restored.data.assets.asset_id == expected
    assert restored.data.sources == config.data.sources
    # Native policy restoration must find the saved asset before creating transforms.
    monkeypatch.setattr("openpi.training.config.DataConfigFactory._load_norm_stats", lambda self, root, asset: asset)
    monkeypatch.setattr("openpi.training.config.ModelTransformFactory.__call__", lambda *args: transforms.Group())
    data = restored.data.create(tmp_path, restored.model)
    assert data.asset_id == data.norm_stats == expected


def test_auto_weights_preserve_natural_mixture_and_snapshot(tmp_path):
    settings = settings_for(tmp_path)
    for source in settings["data"]["sources"]:
        source["weight"] = "auto"
    (tmp_path / "b/meta/episodes.jsonl").write_text(json.dumps({"episode_index": 0, "length": 4}))
    prepare_mixture(settings, base_dir=tmp_path)
    assert settings["mixture"]["proportions"] == [2 / 3, 1 / 3]
    built = g2_config.build_train_config(settings)
    assert [source["weight"] for source in built.data.sources] == [None, None]
    payload = yaml.safe_load(built.checkpoint_assets[g2_config.CHECKPOINT_CONFIG])
    assert [source["weight"] for source in payload["settings"]["data"]["sources"]] == ["auto", "auto"]
    restored = g2_config.build_train_config(g2_config.normalize_settings(payload["settings"]))
    assert restored.data.mixture == built.data.mixture


def test_fingerprint_changes_with_metadata(tmp_path):
    import os
    import shutil

    settings = settings_for(tmp_path)
    previous = settings["mixture"]["fingerprint"]

    # Touching mtime or relocating data.root must not invalidate the fingerprint.
    os.utime(tmp_path / "b/meta/info.json", (1_700_000_000, 1_700_000_000))
    prepare_mixture(settings, base_dir=tmp_path)
    assert settings["mixture"]["fingerprint"] == previous

    relocated = tmp_path / "other_disk"
    for name in ("a", "b"):
        shutil.copytree(tmp_path / name, relocated / name)
    settings["data"]["root"] = str(relocated)
    prepare_mixture(settings, base_dir=relocated)
    assert settings["mixture"]["fingerprint"] == previous

    # Editing metadata content still invalidates the fingerprint.
    info = relocated / "b/meta/info.json"
    value = json.loads(info.read_text())
    value["note"] = "changed source"
    info.write_text(json.dumps(value))
    prepare_mixture(settings, base_dir=relocated)
    assert settings["mixture"]["fingerprint"] != previous


def test_multi_source_resume_uses_saved_asset_and_checks_identity(tmp_path, capsys):
    settings = settings_for(tmp_path)
    checkpoint = tmp_path / "checkpoints/1000"
    for name in ("params", "train_state", "assets"):
        (checkpoint / name).mkdir(parents=True)
    (checkpoint / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 1}))
    for name in ("params", "train_state"):
        (checkpoint / name / "_METADATA").write_text("{}")
    (checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG).write_text(
        yaml.safe_dump(
            {
                "settings": g2_config.public_settings(settings),
                "extra_args": [],
            }
        )
    )
    norm = checkpoint / "assets" / settings["mixture"]["asset_id"] / "norm_stats.json"
    norm.parent.mkdir()
    norm.write_text("{}")
    resolved, _, selected, _ = resolve_resume(settings, (), checkpoint.parent)
    assert selected == checkpoint
    assert g2_config.asset_id(resolved) == settings["mixture"]["asset_id"]
    assert capsys.readouterr().err == ""

    # Older checkpoints with a legacy fingerprint/asset_id still resume cleanly.
    recomputed = copy.deepcopy(settings)
    recomputed["mixture"]["fingerprint"] = "new_portable_fingerprint"
    recomputed["mixture"]["asset_id"] = "mix-newportable1"
    resolved_legacy, _, _, _ = resolve_resume(recomputed, (), checkpoint.parent)
    assert g2_config.asset_id(resolved_legacy) == settings["mixture"]["asset_id"]
    assert capsys.readouterr().err == ""

    # Episode drift within the same sources list warns, keeps checkpoint asset_id, and adopts current disk plan.
    drifted = copy.deepcopy(settings)
    drifted["mixture"]["lengths"][0] = [4]
    drifted["mixture"]["plan"][0] = [1]
    resolved_drifted, _, _, _ = resolve_resume(drifted, (), checkpoint.parent)
    assert g2_config.asset_id(resolved_drifted) == settings["mixture"]["asset_id"]
    assert resolved_drifted["mixture"]["lengths"] == drifted["mixture"]["lengths"]
    assert resolved_drifted["mixture"]["plan"] == drifted["mixture"]["plan"]
    assert "WARNING: Multi-source dataset lengths changed" in capsys.readouterr().err

    # Changing data.sources (e.g., weight or source list) is still rejected.
    changed_sources = copy.deepcopy(settings)
    changed_sources["data"]["sources"][0]["weight"] = 5
    with pytest.raises(ValueError, match="data settings"):
        resolve_resume(changed_sources, (), checkpoint.parent)


def test_multi_source_resume_accepts_string_source_list_and_warns_on_drift(tmp_path, capsys):
    settings = settings_for(tmp_path)
    settings["data"]["sources"] = [{"path": "a", "weight": "auto"}, {"path": "b", "weight": "auto"}]
    prepare_mixture(settings, base_dir=tmp_path)

    checkpoint = tmp_path / "checkpoints/1000"
    for name in ("params", "train_state", "assets"):
        (checkpoint / name).mkdir(parents=True)
    (checkpoint / "_CHECKPOINT_METADATA").write_text(json.dumps({"commit_timestamp_nsecs": 1}))
    for name in ("params", "train_state"):
        (checkpoint / name / "_METADATA").write_text("{}")
    (checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG).write_text(
        yaml.safe_dump({"settings": g2_config.public_settings(settings), "extra_args": []})
    )
    norm = checkpoint / "assets" / settings["mixture"]["asset_id"] / "norm_stats.json"
    norm.parent.mkdir()
    norm.write_text("{}")

    shorthand = copy.deepcopy(settings)
    shorthand["data"]["sources"] = ["a", "b"]
    resolved, _, selected, _ = resolve_resume(shorthand, (), checkpoint.parent)
    assert selected == checkpoint
    assert g2_config.asset_id(resolved) == settings["mixture"]["asset_id"]
    assert capsys.readouterr().err == ""

    drifted = copy.deepcopy(shorthand)
    drifted["mixture"]["lengths"][0] = [4]
    drifted["mixture"]["plan"][0] = [1]
    resolved_drifted, _, _, _ = resolve_resume(drifted, (), checkpoint.parent)
    assert g2_config.asset_id(resolved_drifted) == settings["mixture"]["asset_id"]
    assert "a: episodes 2->1, samples 8->4" in capsys.readouterr().err


def test_multi_source_dry_run_reports_realized_proportions(tmp_path, capsys):
    settings = settings_for(tmp_path)
    source = g2_config.public_settings(settings)
    source["resolved"].pop("mixture")
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump(source))
    spec = importlib.util.spec_from_file_location(
        "g2_source_pipeline_test", g2_config.PROJECT_ROOT / "scripts/g2/train/train_pipeline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(["--config", str(config), "--dry-run"])
    output = capsys.readouterr().out
    assert "75.00%" in output
    assert "25.00%" in output
    assert settings["mixture"]["asset_id"] in output


def test_norm_mixture_uses_all_samples_without_decoding_videos(tmp_path):
    settings = settings_for(tmp_path)
    sources = g2_config.resolve_sources(settings["data"], base_dir=tmp_path)

    class Raw(RecordedDataset):
        def __init__(self, repo_id, root):
            super().__init__()
            self.meta.info = {}
            if Path(root).name == "b":
                for row in self.hf_dataset:
                    row["state.pose"][[0, 10]] += 20

        def __getitem__(self, index):
            raise AssertionError("normalization must not decode images")

    data = DataConfig(
        repo_id="mixture",
        asset_id=settings["mixture"]["asset_id"],
        dataset_factory=DatasetFactory(
            settings["policy"], ("head_color",), sources, mixture=settings["mixture"], seed=settings["training"]["seed"]
        ),
        repack_transforms=transforms.Group(inputs=[RepackG2(settings["policy"], ("head_color",))]),
        data_transforms=transforms.Group(inputs=[G2Inputs(settings["policy"], "right", ("head_color",))]),
    )
    script = g2_config.PROJECT_ROOT / "scripts/compute_norm_stats.py"
    spec = importlib.util.spec_from_file_location("g2_mixture_norm_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = SimpleNamespace(
        data=SimpleNamespace(create=lambda *args: data),
        assets_dirs=tmp_path / "assets",
        model=SimpleNamespace(action_horizon=3),
        batch_size=7,
        num_workers=0,
    )
    with patch("lerobot.common.datasets.lerobot_dataset.LeRobotDataset", Raw):
        loader, batches = module.create_torch_dataloader(data, 3, 7, config.model, 0)
        batches_list = list(loader)
        arrays = [batch["state"] for batch in batches_list]
        weights = np.concatenate([np.asarray(batch["sample_weight"]) for batch in batches_list])
        assert sum(len(value) for value in arrays) == 16
        assert int(weights.sum()) == 32
        assert batches == 3
        module.compute_norm_stats(config)
        capped, batches = module.create_torch_dataloader(data, 3, 7, config.model, 0, max_frames=3)
        capped_batches = list(capped)
        assert batches == 1
        assert sum(len(batch["state"]) for batch in capped_batches) == 3
        assert all("sample_weight" not in batch for batch in capped_batches)
    result = json.loads((config.assets_dirs / data.asset_id / "norm_stats.json").read_text())
    states = np.concatenate(arrays)
    actions = np.concatenate([batch["actions"] for batch in batches_list])
    expanded_states = np.repeat(states, weights.astype(int), axis=0)
    expanded_actions = np.repeat(actions, weights.astype(int), axis=0)
    np.testing.assert_allclose(result["norm_stats"]["state"]["mean"][0], 56.5)
    np.testing.assert_allclose(result["norm_stats"]["state"]["mean"], expanded_states.mean(axis=0), atol=1e-5)
    np.testing.assert_allclose(result["norm_stats"]["state"]["std"], expanded_states.std(axis=0), atol=1e-5)
    np.testing.assert_allclose(
        result["norm_stats"]["actions"]["mean"], expanded_actions.reshape(-1, actions.shape[-1]).mean(axis=0), atol=1e-5
    )
    np.testing.assert_allclose(
        result["norm_stats"]["actions"]["std"], expanded_actions.reshape(-1, actions.shape[-1]).std(axis=0), atol=1e-5
    )


def test_weighted_running_statistics_matches_repeated_updates():
    from g2_policy_protocol.processing.statistics import RunningStatistics
    from openpi.adapters.g2.data import WeightedRunningStatistics

    rng = np.random.default_rng(42)
    # 3D actions-like batches with varying integer weights including zero and large multiplicities.
    batches = [
        (rng.normal(loc=0.0, scale=1.0, size=(5, 4, 3)).astype(np.float32), np.array([1, 3, 0, 12, 2])),
        (rng.normal(loc=2.5, scale=0.5, size=(4, 4, 3)).astype(np.float32), np.array([0, 0, 0, 0])),
        (rng.normal(loc=-1.5, scale=2.0, size=(6, 4, 3)).astype(np.float32), np.array([181, 5, 1, 7, 0, 20])),
    ]
    weighted = WeightedRunningStatistics()
    reference = RunningStatistics()
    for values, weights in batches:
        weighted.update(values, weights=weights)
        repeated = [values[i : i + 1] for i, w in enumerate(weights) for _ in range(int(w))]
        if repeated:
            reference.update(np.concatenate(repeated, axis=0))

    actual = weighted.get_statistics()
    expected = reference.get_statistics()
    for key in ("mean", "std"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-5, atol=1e-5)
    for key in ("q01", "q99"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-3, atol=1e-3)


def test_deduplicated_and_subsampled_norm_datasets_work_with_spawned_workers():
    from datasets import Dataset
    from g2_policy_protocol.contracts.policy import resolve_policy
    from g2_policy_protocol.processing.mixture import MixtureIndex
    from g2_policy_protocol.processing.temporal_dataset import TemporalDataset
    from torch.utils.data import DataLoader

    raw_a = RecordedDataset()
    raw_a.hf_dataset = Dataset.from_list(raw_a.hf_dataset).with_format("torch")
    raw_b = RecordedDataset()
    for row in raw_b.hf_dataset:
        row["state.pose"][[0, 10]] += 10
    raw_b.hf_dataset = Dataset.from_list(raw_b.hf_dataset).with_format("torch")
    policy = resolve_policy({"timing": {"sample_hz": 4}}, horizon=3)
    part_a = TemporalDataset(raw_a, policy, ("head_color",), 3)
    part_b = TemporalDataset(raw_b, policy, ("head_color",), 3)

    # Single-source subsample still respects max_frames.
    single_norm = G2Dataset([part_a], ("head_color",)).normalization_dataset()
    single_sub = single_norm.subsample_for_normalization(3)
    assert len(single_sub) == 3
    assert "sample_weight" not in single_sub[0]

    # Multi-source deduplicated + subsampled views pickle cleanly under spawn workers.
    index = MixtureIndex([[4, 4], [4, 4]], weights=[3.0, 1.0], seed=0)
    mixed_norm = G2Dataset([part_a, part_b], ("head_color",), index).normalization_dataset()
    assert len(mixed_norm) == 16
    loader = DataLoader(mixed_norm, batch_size=5, num_workers=2, multiprocessing_context="spawn", timeout=30)
    batches = list(loader)
    assert sum(len(b["sample_weight"]) for b in batches) == 16
    assert int(sum(b["sample_weight"].sum().item() for b in batches)) == 32

    mixed_sub = mixed_norm.subsample_for_normalization(5, seed=0)
    assert len(mixed_sub) == 5
    sub_loader = DataLoader(mixed_sub, batch_size=3, num_workers=2, multiprocessing_context="spawn", timeout=30)
    sub_batches = list(sub_loader)
    assert sum(len(b["g2.actions"]) for b in sub_batches) == 5
    assert all("sample_weight" not in b for b in sub_batches)


@pytest.mark.parametrize("kind", ["pose", "joint"])
@pytest.mark.parametrize("reference", ["state", "action"])
def test_norm_column_cache_preserves_resampling_boundaries_and_owned_arrays(kind, reference):
    from datasets import Dataset
    from g2_policy_protocol.contracts.policy import resolve_policy
    from g2_policy_protocol.processing.temporal_dataset import TemporalDataset

    raw = RecordedDataset()
    for row in raw.hf_dataset:
        row["state.arm_base"] = row["state.pose"][:9].copy()
    raw.meta.features["state.arm_base"] = {}
    raw.hf_dataset = Dataset.from_list(raw.hf_dataset).with_format("torch")
    policy = resolve_policy(
        {
            "state": {
                "pose": {
                    "coordinates": {"parent_frame": "arm_base_link"},
                    "delta": True,
                    "method": "se3",
                    "reference": {"source": "state", "scope": "chunk"},
                },
                "joint": {
                    "enabled": True,
                    "delta": True,
                    "method": "component",
                    "reference": {"source": reference, "scope": "chunk"},
                },
            },
            "action": {
                "pose": {"enabled": kind == "pose"},
                "joint": {
                    "enabled": kind == "joint",
                    "delta": True,
                    "method": "component",
                    "reference": {"source": reference, "scope": "chunk"},
                },
            },
            "timing": {"sample_hz": 8, "history_steps": 2},
        },
        horizon=5,
    )
    temporal = TemporalDataset(raw, policy, ("head_color",), 5)
    cached = G2Dataset([temporal], ("head_color",)).normalization_dataset()
    rows = cached.dataset.parts[0]._normalization_rows  # noqa: SLF001
    rows.block_size = 3  # Exercise block eviction and windows spanning block boundaries.
    assert rows.rows.column_names == sorted(
        {"state.pose", "state.joint", "state.arm_base", f"action.{kind}"}
        | ({"action.joint"} if reference == "action" else set())
    )
    repack = RepackG2(policy, ("head_color",))
    encode = G2Inputs(policy, "both", ("head_color",))
    for index in [*range(len(temporal)), 0, len(temporal) - 1]:
        expected = temporal.sample(index, images=False)
        expected["observation.images.head_color"] = np.zeros((3, 1, 1), np.uint8)
        actual = cached[index]
        for key in ("state", "actions"):
            np.testing.assert_array_equal(encode(repack(actual))[key], encode(repack(expected))[key])
        assert len(rows._blocks) <= 2  # noqa: SLF001
    sample = cached[0]
    sample["state.pose"][:] = -100
    sample["g2.actions"][:] = -100
    np.testing.assert_array_equal(cached[0]["state.pose"], temporal.sample(0, images=False)["state.pose"])
    assert temporal._normalization_rows is None  # noqa: SLF001
    restored = pickle.loads(pickle.dumps(cached))
    assert not restored.dataset.parts[0]._normalization_rows._blocks  # noqa: SLF001
    np.testing.assert_array_equal(restored[0]["g2.actions"], cached[0]["g2.actions"])


def test_norm_column_cache_works_with_spawned_workers_and_partial_batches():
    from datasets import Dataset
    from g2_policy_protocol.contracts.policy import resolve_policy
    from g2_policy_protocol.processing.temporal_dataset import TemporalDataset
    from torch.utils.data import DataLoader

    raw = RecordedDataset()
    raw.hf_dataset = Dataset.from_list(raw.hf_dataset).with_format("torch")
    policy = resolve_policy({"timing": {"sample_hz": 4}}, horizon=3)
    cached = G2Dataset([TemporalDataset(raw, policy, ("head_color",), 3)], ("head_color",)).normalization_dataset()
    expected = np.stack([cached[index]["g2.actions"] for index in range(len(cached))])
    loader = DataLoader(cached, batch_size=3, num_workers=2, multiprocessing_context="spawn", timeout=30)
    batches = list(loader)
    assert [len(batch["g2.actions"]) for batch in batches] == [3, 3, 2]
    np.testing.assert_array_equal(np.concatenate([batch["g2.actions"].numpy() for batch in batches]), expected)
