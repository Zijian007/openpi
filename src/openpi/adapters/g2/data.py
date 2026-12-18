"""G2 dataset construction, episode-safe temporal sampling, and native config integration."""

import copy
import dataclasses
import logging
import pathlib
from pathlib import Path

import numpy as np
from g2_policy_protocol.contracts.dataset import (
    action_label_column,
    validate_dataset_contract,
)
from g2_policy_protocol.contracts.policy import state_uses_kind
from g2_policy_protocol.processing.encoding import (
    action_dimensions,
    references_from_sample,
)
from g2_policy_protocol.processing.mixture import MixtureIndex
from g2_policy_protocol.processing.temporal_dataset import TemporalDataset
from typing_extensions import override

from openpi import transforms as native_transforms
from openpi.adapters.g2 import transforms as g2
from openpi.adapters.g2.config import POLICY_DEFAULTS, cameras_for_arm
from openpi.adapters.g2.contract import CAMERA_OBSERVATION_KEYS
from openpi.models import model as _model
from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory

__all__ = ["DatasetFactory", "LeRobotG2DataConfig", "RepackG2", "TemporalDataset", "action_label_column"]


@dataclasses.dataclass(frozen=True)
class RepackG2(native_transforms.DataTransformFn):
    policy: dict
    cameras: tuple[str, ...]

    def __call__(self, data):
        pose = state_uses_kind(self.policy, "pose")
        joint = state_uses_kind(self.policy, "joint")
        if joint and not pose:
            obs_state = data["state.joint"]
        elif pose:
            obs_state = data["state.pose"]
        elif "state.pose" in data:
            obs_state = data["state.pose"]
        elif "state.joint" in data:
            obs_state = data["state.joint"]
        else:
            obs_state = np.zeros((0,), dtype=np.float32)
        result = {
            "observation/state": obs_state,
            "actions": data.get("g2.actions", data.get(action_label_column(self.policy))),
        }
        result.update(references_from_sample(data))
        if data.get("g2.normalization", False):
            result["g2.normalization"] = True
        if "sample_weight" in data:
            result["sample_weight"] = data["sample_weight"]
        for camera in self.cameras:
            result[CAMERA_OBSERVATION_KEYS[camera]] = data[f"observation.images.{camera}"]
        if "prompt" in data:
            result["prompt"] = data["prompt"]
        elif "task" in data:
            result["prompt"] = data["task"]
        if result["actions"] is None:
            result.pop("actions")
        return result


@dataclasses.dataclass(frozen=True)
class DatasetFactory:
    policy: dict
    cameras: tuple[str, ...]
    sources: list[dict] | None = None
    root: str | None = None
    mixture: dict | None = None
    seed: int = 0

    @staticmethod
    def normalization_statistics():
        return WeightedRunningStatistics()

    def __call__(self, data_config, horizon, model_config):
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

        if self.sources is None:
            dataset = (
                LeRobotDataset(data_config.repo_id)
                if self.root is None
                else LeRobotDataset(data_config.repo_id, root=Path(self.root))
            )
            return G2Dataset([TemporalDataset(dataset, self.policy, self.cameras, horizon)], self.cameras)
        parts, lengths = [], []
        for source in self.sources:
            try:
                dataset = LeRobotDataset(source["repo_id"], root=Path(source["path"]))
                validate_dataset_contract(
                    dataset.meta.features,
                    dataset.meta.info,
                    self.policy,
                    tuple(f"observation.images.{camera}" for camera in self.cameras),
                )
                parts.append(TemporalDataset(dataset, self.policy, self.cameras, horizon))
                lengths.append(
                    temporal_lengths(dataset.episode_data_index, dataset.meta.fps, self.policy["timing"]["sample_hz"])
                )
            except (ValueError, KeyError) as error:
                raise ValueError(f"Source {source['name']}: {error}") from error
        if self.mixture is not None and lengths != self.mixture["lengths"]:
            raise ValueError("Dataset episode lengths changed after resolving the mixture")
        index = MixtureIndex(
            lengths,
            [source["weight"] for source in self.sources],
            self.seed,
            plan=None if self.mixture is None else self.mixture["plan"],
        )
        logging.info(
            "G2 mixture: %s",
            ", ".join(
                f"{source['name']}={ratio:.2%}" for source, ratio in zip(self.sources, index.proportions, strict=True)
            ),
        )
        return G2Dataset(parts, self.cameras, index)


def temporal_lengths(bounds, fps, sample_hz):
    return [
        int(np.floor((int(stop) - int(start) - 1) * sample_hz / fps + 1e-7)) + 1
        for start, stop in zip(bounds["from"], bounds["to"], strict=True)
    ]


class G2Dataset:
    """Keep all temporal windows inside their source, including virtual copies."""

    def __init__(self, parts, cameras, index=None):
        self.parts, self.cameras, self.index = parts, cameras, index

    def __len__(self):
        return len(self.parts[0]) if self.index is None else len(self.index)

    def sample(self, index, *, images=True):
        source, local, _ = (0, index, 0) if self.index is None else self.index.locate(index)
        return self.parts[source].sample(local, images=images)

    def __getitem__(self, index):
        return self.sample(index)

    def normalization_dataset(self):
        return G2NormalizationDataset(self)


class WeightedRunningStatistics:
    """Running statistics supporting per-sample multiplicity weights without virtual copies."""

    def __init__(self):
        from g2_policy_protocol.processing.statistics import RunningStatistics

        self._stats = RunningStatistics()

    def update(self, batch: np.ndarray, weights: np.ndarray | None = None) -> None:
        batch = np.asarray(batch)
        if weights is None:
            self._stats.update(batch)
            return
        sample_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if batch.ndim < 2 or batch.shape[0] != sample_weights.shape[0]:
            raise ValueError(
                f"Sample weights shape {sample_weights.shape} does not match batch leading dimension {batch.shape}."
            )
        if np.any(sample_weights < 0) or not np.all(np.isfinite(sample_weights)):
            raise ValueError("Sample weights must be finite and non-negative.")
        flat_batch = batch.reshape(-1, batch.shape[-1])
        repeat_factor = flat_batch.shape[0] // sample_weights.shape[0]
        flat_weights = np.repeat(sample_weights, repeat_factor)
        mask = flat_weights > 0
        if not np.any(mask):
            return
        values = flat_batch[mask].astype(np.float64, copy=False)
        flat_weights = flat_weights[mask]
        batch_weight = float(np.sum(flat_weights))
        vector_length = values.shape[-1]
        weight_col = flat_weights[:, None]
        batch_mean = np.sum(values * weight_col, axis=0) / batch_weight
        batch_mean_of_squares = np.sum((values**2) * weight_col, axis=0) / batch_weight
        stats = self._stats
        if stats._count == 0:  # noqa: SLF001
            stats._mean = batch_mean  # noqa: SLF001
            stats._mean_of_squares = batch_mean_of_squares  # noqa: SLF001
            stats._min = np.min(values, axis=0)  # noqa: SLF001
            stats._max = np.max(values, axis=0)  # noqa: SLF001
            stats._histograms = [np.zeros(stats._num_quantile_bins, dtype=np.float64) for _ in range(vector_length)]  # noqa: SLF001
            stats._bin_edges = [  # noqa: SLF001
                np.linspace(stats._min[i] - 1e-10, stats._max[i] + 1e-10, stats._num_quantile_bins + 1)  # noqa: SLF001
                for i in range(vector_length)
            ]
            stats._count = batch_weight  # noqa: SLF001
        else:
            if vector_length != stats._mean.size:  # noqa: SLF001
                raise ValueError("The length of new vectors does not match the initialized vector length.")
            new_max = np.max(values, axis=0)
            new_min = np.min(values, axis=0)
            max_changed = np.any(new_max > stats._max)  # noqa: SLF001
            min_changed = np.any(new_min < stats._min)  # noqa: SLF001
            stats._max = np.maximum(stats._max, new_max)  # noqa: SLF001
            stats._min = np.minimum(stats._min, new_min)  # noqa: SLF001
            if max_changed or min_changed:
                stats._adjust_histograms()  # noqa: SLF001
            stats._count += batch_weight  # noqa: SLF001
            stats._mean = stats._mean + (batch_mean - stats._mean) * (batch_weight / stats._count)  # noqa: SLF001
            stats._mean_of_squares = stats._mean_of_squares + (batch_mean_of_squares - stats._mean_of_squares) * (  # noqa: SLF001
                batch_weight / stats._count
            )
        for i in range(vector_length):
            hist, _ = np.histogram(values[:, i], bins=stats._bin_edges[i], weights=flat_weights)  # noqa: SLF001
            stats._histograms[i] += hist  # noqa: SLF001

    def get_statistics(self) -> dict[str, np.ndarray]:
        return self._stats.get_statistics()


class _DeduplicatedMixtureIndex:
    """Collapse repeated episode rows in a MixtureIndex into unique rows with multiplicity weights."""

    def __init__(self, index: MixtureIndex):
        rows = []
        ends = []
        cursor = 0
        for row in index.rows:
            if rows and rows[-1]["source"] == row["source"] and rows[-1]["episode"] == row["episode"]:
                rows[-1]["weight"] += 1
            else:
                length = int(row["stop"]) - int(row["start"])
                rows.append(
                    {
                        "source": int(row["source"]),
                        "episode": int(row["episode"]),
                        "start": int(row["start"]),
                        "from": cursor,
                        "to": cursor + length,
                        "weight": 1,
                    }
                )
                cursor += length
                ends.append(cursor)
        self.rows = rows
        self.ends = np.asarray(ends, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.ends[-1]) if len(self.ends) else 0

    def locate(self, index: int) -> tuple[int, int, int]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = int(np.searchsorted(self.ends, index, side="right"))
        row = self.rows[episode]
        return row["source"], row["start"] + index - row["from"], row["weight"]


class _SubsampledNormalizationDataset:
    """Weighted-proportional subsample of a virtual mixture for capped normalization stats."""

    def __init__(self, dataset: G2Dataset, virtual_indices: np.ndarray):
        self.dataset = dataset
        self.virtual_indices = virtual_indices

    def __len__(self) -> int:
        return len(self.virtual_indices)

    def __getitem__(self, index: int):
        sample = self.dataset.sample(int(self.virtual_indices[index]), images=False)
        sample["g2.normalization"] = True
        for camera in self.dataset.cameras:
            sample[f"observation.images.{camera}"] = np.zeros((3, 1, 1), np.uint8)
        return sample


class G2NormalizationDataset:
    def __init__(self, dataset):
        self.dataset = G2Dataset(
            [part.normalization_dataset() for part in dataset.parts], dataset.cameras, dataset.index
        )
        self._dedup_index = None if dataset.index is None else _DeduplicatedMixtureIndex(dataset.index)

    def __len__(self):
        return len(self.dataset) if self._dedup_index is None else len(self._dedup_index)

    def subsample_for_normalization(self, max_frames: int, seed: int = 0):
        """Draw max_frames proportionally to mixture weights when capping below unique length."""
        if max_frames >= len(self):
            return self
        selected = np.random.default_rng(seed).choice(len(self.dataset), size=max_frames, replace=False)
        selected.sort()
        return _SubsampledNormalizationDataset(self.dataset, selected)

    def __getitem__(self, index):
        if self._dedup_index is None:
            sample = self.dataset.sample(index, images=False)
        else:
            source, local, weight = self._dedup_index.locate(index)
            sample = self.dataset.parts[source].sample(local, images=False)
            sample["sample_weight"] = np.float64(weight)
        sample["g2.normalization"] = True
        # G2Inputs expects camera keys. Tiny placeholders are discarded before collate.
        for camera in self.dataset.cameras:
            sample[f"observation.images.{camera}"] = np.zeros((3, 1, 1), np.uint8)
        return sample


@dataclasses.dataclass(frozen=True)
class LeRobotG2DataConfig(DataConfigFactory):
    arm: str = "both"
    cameras: tuple[str, ...] | None = None
    policy: dict = dataclasses.field(default_factory=lambda: copy.deepcopy(POLICY_DEFAULTS))
    sources: list[dict] | None = None
    data_root: str | None = None
    mixture: dict | None = None
    seed: int = 0
    input_layout: str = "legacy"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        policy = copy.deepcopy(self.policy)
        selected = cameras_for_arm(self.arm, self.cameras)
        dim, _ = action_dimensions(policy, self.arm)
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            dataset_factory=DatasetFactory(policy, selected, self.sources, self.data_root, self.mixture, self.seed),
            repack_transforms=native_transforms.Group(inputs=[RepackG2(policy, selected)]),
            data_transforms=native_transforms.Group(
                inputs=[g2.G2Inputs(policy=policy, arm=self.arm, cameras=selected, input_layout=self.input_layout)],
                outputs=[g2.G2Outputs(action_dim=dim)],
            ),
            model_transforms=ModelTransformFactory()(model_config),
            action_sequence_keys=(action_label_column(policy),),
        )
