import copy

import numpy as np
from g2_policy_protocol.processing.statistics import RunningStatistics
from openpi.adapters.g2 import config
from openpi.adapters.g2.data import RepackG2, TemporalDataset
from openpi.adapters.g2.pi05_inputs import FLAT_HISTORY, LATEST_IMAGE
from openpi.adapters.g2.tests.dataset_test import RecordedDataset
from openpi.adapters.g2.transforms import G2Inputs
from openpi.shared.normalize import RunningStats


def test_latest_image_layout_keeps_full_state_history_and_newest_full_res_frame():
    policy = copy.deepcopy(config.POLICY_DEFAULTS)
    policy["timing"].update(history_steps=2, sample_hz=4)
    sample = TemporalDataset(RecordedDataset(), policy, ("head_color",), 3)[2]
    # Mark older and newer frames with distinct solid colors to prove only the latest frame is kept.
    frames = np.zeros((2, 224, 224, 3), np.uint8)
    frames[0, ..., 0] = 200
    frames[1, ..., 1] = 150
    sample["observation.images.head_color"] = frames
    packed = RepackG2(policy, ("head_color",))(sample)
    latest = G2Inputs(policy, "both", ("head_color",), input_layout=LATEST_IMAGE)(packed)
    assert latest["state"].shape == (40,)
    assert latest["image"]["base_0_rgb"].shape == (224, 224, 3)
    np.testing.assert_array_equal(latest["image"]["base_0_rgb"], frames[1])


def test_explicit_flat_history_uses_one_shared_contact_sheet_and_keeps_all_states():
    policy = copy.deepcopy(config.POLICY_DEFAULTS)
    policy["timing"].update(history_steps=2, sample_hz=4)
    sample = TemporalDataset(RecordedDataset(), policy, ("head_color",), 3)[2]
    packed = RepackG2(policy, ("head_color",))(sample)
    aligned = G2Inputs(policy, "both", ("head_color",), input_layout=FLAT_HISTORY)(packed)
    legacy = G2Inputs(policy, "both", ("head_color",))(packed)
    assert aligned["state"].shape == (40,)
    assert aligned["image"]["base_0_rgb"].shape == (224, 224, 3)
    assert legacy["image"]["base_0_rgb"].shape == (224, 448, 3)
    np.testing.assert_array_equal(aligned["state"], legacy["state"])
    np.testing.assert_array_equal(aligned["actions"], legacy["actions"])
    np.testing.assert_array_equal(aligned["image"]["base_0_rgb"][:56], 0)


def test_old_snapshot_without_layout_keeps_legacy_preprocessing():
    settings = config.public_settings(config.load_settings())
    settings.get("resolved", {}).pop("input_layout", None)
    restored = config.normalize_settings(settings)
    assert restored["model"]["input_layout"] == "legacy"
    assert config.load_settings()["model"]["input_layout"] == LATEST_IMAGE


def test_shared_g2_statistics_match_openpi_for_same_batches():
    rng = np.random.default_rng(42)
    native, shared = RunningStats(), RunningStatistics()
    for count in (64, 64, 13):
        vectors = rng.normal(size=(count, 50, 20)).astype(np.float32)
        vectors[..., 9] = 0.5
        native.update(vectors)
        shared.update(vectors)
    result = native.get_statistics()
    for key, value in shared.get_statistics().items():
        np.testing.assert_array_equal(getattr(result, key), value)
