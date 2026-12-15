"""Self-contained G2 deployment bundle export and manifest-based model restoration.

Keep top-level imports lightweight: exporting or validating a bundle must not initialize JAX.
"""

from __future__ import annotations

import copy
import dataclasses
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any

from g2_policy_protocol.contracts import policy as policy_contract_lib
from g2_policy_protocol.processing.encoding import state_width
import yaml

from openpi.adapters.g2 import config as g2_config
from openpi.adapters.g2 import resume as g2_resume
from openpi.adapters.g2.pi05_inputs import VALID_INPUT_LAYOUTS
from openpi.shared import download

BUNDLE_FORMAT = "g2_openpi_deploy_v1"
MANIFEST_FILENAME = "policy_manifest.yaml"
NORM_STATS_FILENAME = "norm_stats.json"
TOKENIZER_RELPATH = "tokenizer/paligemma_tokenizer.model"
PALIGEMMA_TOKENIZER_URI = "gs://big_vision/paligemma_tokenizer.model"

_FINETUNING_MODULES = ("vision", "language", "action_expert")
_VALID_FINETUNING_MODES = ("full", "lora", "frozen")
_VALID_LORA_TARGETS = {"vision": {"attention", "ffn"}, "language": {"attention", "ffn"}, "action_expert": {"attention", "ffn"}}
_VALID_ARMS = ("both", "left", "right")
_VALID_INPUT_LAYOUTS = VALID_INPUT_LAYOUTS
_TOP_LEVEL_FIELDS = {"format", "model", "arm", "cameras", "image_size", "policy", "tokenizer", "provenance"}
_MODEL_FIELDS = {"type", "discrete_state_input", "input_layout", "finetuning"}
_LORA_FIELDS = {"rank", "alpha", "targets", "rslora"}


@dataclasses.dataclass(frozen=True)
class ExportResult:
    source_checkpoint: Path
    output_dir: Path
    manifest: dict[str, Any]
    params_bytes: int
    total_bytes: int
    skipped_train_state_bytes: int
    tokenizer_included: bool


def is_deploy_bundle(path: str | Path) -> bool:
    """Return True when path is a G2 self-contained deployment bundle directory."""
    return (Path(path) / MANIFEST_FILENAME).is_file()


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def _state_dimension(policy: dict[str, Any], arm: str) -> int:
    return state_width(policy, arm)


def _validate_finetuning_manifest(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("manifest.model.finetuning must be a mapping")
    unknown_modules = raw.keys() - set(_FINETUNING_MODULES)
    missing_modules = set(_FINETUNING_MODULES) - raw.keys()
    if unknown_modules:
        raise ValueError(f"Unknown manifest.model.finetuning module: {sorted(unknown_modules)[0]}")
    if missing_modules:
        raise ValueError(f"Missing manifest.model.finetuning module: {sorted(missing_modules)[0]}")

    normalized: dict[str, Any] = {}
    for module in _FINETUNING_MODULES:
        spec = raw[module]
        if not isinstance(spec, dict):
            raise ValueError(f"manifest.model.finetuning.{module} must be a mapping")
        unknown = spec.keys() - {"mode", "lora"}
        if unknown:
            raise ValueError(f"Unknown field in manifest.model.finetuning.{module}: {sorted(unknown)[0]}")
        mode = spec.get("mode")
        if mode not in _VALID_FINETUNING_MODES:
            raise ValueError(f"manifest.model.finetuning.{module}.mode must be one of {_VALID_FINETUNING_MODES}")
        if mode == "lora":
            lora = spec.get("lora")
            if not isinstance(lora, dict):
                raise ValueError(f"manifest.model.finetuning.{module}.lora must be a mapping when mode is lora")
            unknown_lora = lora.keys() - _LORA_FIELDS
            missing_lora = _LORA_FIELDS - lora.keys()
            if unknown_lora:
                raise ValueError(f"Unknown LoRA field in {module}: {sorted(unknown_lora)[0]}")
            if missing_lora:
                raise ValueError(f"Missing LoRA field in {module}: {sorted(missing_lora)[0]}")
            rank = lora["rank"]
            alpha = lora["alpha"]
            targets = lora["targets"]
            rslora = lora["rslora"]
            if type(rank) is not int or rank <= 0:
                raise ValueError(f"manifest.model.finetuning.{module}.lora.rank must be a positive integer")
            if type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
                raise ValueError(f"manifest.model.finetuning.{module}.lora.alpha must be a positive finite number")
            if (
                not isinstance(targets, list)
                or not targets
                or any(target not in _VALID_LORA_TARGETS[module] for target in targets)
                or len(set(targets)) != len(targets)
            ):
                raise ValueError(f"Invalid manifest.model.finetuning.{module}.lora.targets: {targets!r}")
            if type(rslora) is not bool:
                raise ValueError(f"manifest.model.finetuning.{module}.lora.rslora must be a boolean")
            normalized[module] = {
                "mode": "lora",
                "lora": {
                    "rank": rank,
                    "alpha": float(alpha),
                    "targets": list(targets),
                    "rslora": rslora,
                },
            }
        else:
            normalized[module] = {"mode": mode}
    return normalized


def validate_manifest(raw: Any) -> dict[str, Any]:
    """Validate and return a normalized copy of policy_manifest.yaml."""
    if not isinstance(raw, dict):
        raise ValueError(f"{MANIFEST_FILENAME} must contain a YAML mapping")
    unknown = raw.keys() - _TOP_LEVEL_FIELDS
    if unknown:
        raise ValueError(f"Unknown field in {MANIFEST_FILENAME}: {sorted(unknown)[0]}")
    if raw.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"Unsupported bundle format {raw.get('format')!r}; expected {BUNDLE_FORMAT!r}")

    model = raw.get("model")
    if not isinstance(model, dict):
        raise ValueError("manifest.model must be a mapping")
    unknown_model = model.keys() - _MODEL_FIELDS
    missing_model = _MODEL_FIELDS - model.keys()
    if unknown_model:
        raise ValueError(f"Unknown manifest.model field: {sorted(unknown_model)[0]}")
    if missing_model:
        raise ValueError(f"Missing manifest.model field: {sorted(missing_model)[0]}")
    if model["type"] != "pi05":
        raise ValueError(f"Unsupported manifest.model.type {model['type']!r}; expected 'pi05'")
    if type(model["discrete_state_input"]) is not bool:
        raise ValueError("manifest.model.discrete_state_input must be a boolean")
    if model["input_layout"] not in _VALID_INPUT_LAYOUTS:
        raise ValueError(f"manifest.model.input_layout must be one of {_VALID_INPUT_LAYOUTS}")
    finetuning = _validate_finetuning_manifest(model["finetuning"])

    arm = raw.get("arm")
    if arm not in _VALID_ARMS:
        raise ValueError(f"manifest.arm must be one of {_VALID_ARMS}")

    cameras = raw.get("cameras")
    if not isinstance(cameras, list) or not cameras or any(not isinstance(cam, str) or not cam for cam in cameras):
        raise ValueError("manifest.cameras must be a nonempty list of camera names")
    selected = list(g2_config.cameras_for_arm(arm, tuple(cameras)))

    img_size = raw.get("image_size")
    if (
        not isinstance(img_size, list)
        or len(img_size) != 2
        or any(type(dim) is not int or dim <= 0 for dim in img_size)
    ):
        raise ValueError("manifest.image_size must be [height, width] with positive integers")
    if tuple(img_size) != (224, 224):
        raise ValueError("OpenPI Pi05 deploy bundle requires image_size: [224, 224]")

    policy_raw = raw.get("policy")
    if not isinstance(policy_raw, dict) or not policy_raw:
        raise ValueError("manifest.policy must be a nonempty policy contract mapping")
    horizon = policy_raw.get("timing", {}).get("action_horizon") if isinstance(policy_raw.get("timing"), dict) else None
    resolved_policy = policy_contract_lib.resolve_policy(policy_raw, horizon=horizon)

    state_dim = _state_dimension(resolved_policy, arm)
    if state_dim > 0 and not model["discrete_state_input"]:
        raise ValueError(
            f"manifest.model.discrete_state_input must be true for Pi0.5 when state dimension ({state_dim}) > 0"
        )
    if state_dim == 0 and model["discrete_state_input"]:
        raise ValueError("manifest.model.discrete_state_input must be false when state dimension is 0 (vision-only)")

    tokenizer = raw.get("tokenizer")
    if tokenizer is not None:
        if not isinstance(tokenizer, str) or not tokenizer.strip() or Path(tokenizer).is_absolute():
            raise ValueError("manifest.tokenizer must be null or a relative path inside the bundle")
        if ".." in Path(tokenizer).parts:
            raise ValueError("manifest.tokenizer must stay inside the bundle directory")

    provenance = raw.get("provenance")
    if provenance is not None and not isinstance(provenance, dict):
        raise ValueError("manifest.provenance must be a mapping when provided")

    result: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "model": {
            "type": "pi05",
            "discrete_state_input": model["discrete_state_input"],
            "input_layout": model["input_layout"],
            "finetuning": finetuning,
        },
        "arm": arm,
        "cameras": selected,
        "image_size": list(img_size),
        "policy": copy.deepcopy(resolved_policy),
        "tokenizer": tokenizer,
    }
    if provenance is not None:
        result["provenance"] = copy.deepcopy(provenance)
    return result


def read_manifest(bundle_dir: str | Path) -> dict[str, Any]:
    """Read and validate policy_manifest.yaml from a deploy bundle directory."""
    manifest_path = Path(bundle_dir) / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Deploy bundle manifest not found: {manifest_path}")
    return validate_manifest(yaml.safe_load(manifest_path.read_text()))


def build_model_config_from_manifest(manifest: dict[str, Any]):
    """Construct a Pi0Config directly from a validated deploy manifest, without TrainConfig."""
    from openpi.models import pi0_config

    model_spec = manifest["model"]
    finetuning = model_spec["finetuning"]
    policy = manifest["policy"]
    arm = manifest["arm"]

    adapters = {
        f"{module}_lora": pi0_config.LoRAOptions(
            rank=spec["lora"]["rank"],
            alpha=spec["lora"]["alpha"],
            targets=tuple(spec["lora"]["targets"]),
            rslora=spec["lora"]["rslora"],
        )
        if spec["mode"] == "lora"
        else None
        for module, spec in finetuning.items()
    }
    base_model = pi0_config.Pi0Config(pi05=True, action_horizon=policy["timing"]["action_horizon"])
    state_dim = _state_dimension(policy, arm)
    max_token_len = max(base_model.max_token_len, 6 * state_dim + 96) if state_dim > 32 else base_model.max_token_len
    return dataclasses.replace(
        base_model,
        paligemma_variant="gemma_2b_lora" if finetuning["language"]["mode"] == "lora" else "gemma_2b",
        action_expert_variant="gemma_300m_lora" if finetuning["action_expert"]["mode"] == "lora" else "gemma_300m",
        discrete_state_input=model_spec["discrete_state_input"],
        max_token_len=max_token_len,
        **adapters,
    )


def _find_norm_stats_file(assets_dir: Path, asset_id: str | None = None) -> Path:
    """Locate norm_stats.json under checkpoint/assets without importing JAX/Orbax."""
    if asset_id:
        preferred = assets_dir / asset_id / NORM_STATS_FILENAME
        if preferred.is_file():
            return preferred
        matches = sorted(assets_dir.glob(f"**/{NORM_STATS_FILENAME}")) if assets_dir.is_dir() else []
        available = [str(path.relative_to(assets_dir)) for path in matches]
        raise FileNotFoundError(
            f"Expected {preferred} for asset_id={asset_id!r}; available={available}"
        )
    matches = sorted(assets_dir.glob(f"**/{NORM_STATS_FILENAME}")) if assets_dir.is_dir() else []
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Could not find {NORM_STATS_FILENAME} under {assets_dir}")
    raise FileNotFoundError(
        f"Multiple {NORM_STATS_FILENAME} files found under {assets_dir} and no asset_id was specified"
    )


def _validate_source_checkpoint(checkpoint_dir: Path) -> None:
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {checkpoint_dir}")
    if not (checkpoint_dir / "params" / "_METADATA").is_file():
        raise FileNotFoundError(f"Checkpoint is missing params/_METADATA: {checkpoint_dir / 'params'}")
    snapshot = checkpoint_dir / "assets" / g2_config.CHECKPOINT_CONFIG
    if not snapshot.is_file():
        raise FileNotFoundError(f"Checkpoint is missing {snapshot}")
    meta_file = checkpoint_dir / "_CHECKPOINT_METADATA"
    if meta_file.is_file():
        metadata = json.loads(meta_file.read_text())
        if not metadata.get("commit_timestamp_nsecs"):
            raise ValueError(f"Checkpoint is not committed yet (missing commit_timestamp_nsecs): {checkpoint_dir}")


def resolve_checkpoint_for_export(
    *,
    checkpoint: str | Path | None = None,
    run: str | Path | None = None,
) -> Path:
    """Resolve either an explicit checkpoint step dir or the latest complete step in a run dir."""
    if (checkpoint is None) == (run is None):
        raise ValueError("Specify exactly one of --checkpoint or --run")
    if run is not None:
        run_dir = Path(run).expanduser().resolve()
        ckpt_dir = run_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            raise FileNotFoundError(f"Run directory has no checkpoints/ folder: {run_dir}")
        resolved = g2_resume.latest_checkpoint(ckpt_dir)
    else:
        resolved = Path(checkpoint).expanduser().resolve()
    _validate_source_checkpoint(resolved)
    return resolved


def default_export_output(checkpoint_dir: Path) -> Path:
    """Return runs/<exp>/exports/step_<step> for standard G2 checkpoint directories."""
    resolved = checkpoint_dir.resolve()
    if resolved.parent.name == "checkpoints" and resolved.name.isdecimal():
        return resolved.parent.parent / "exports" / f"step_{resolved.name}"
    raise ValueError(
        f"Cannot infer default --output for non-standard checkpoint path {resolved}; pass --output PATH explicitly"
    )


def build_manifest_from_checkpoint(checkpoint_dir: Path, *, include_tokenizer: bool = True) -> dict[str, Any]:
    """Extract only deployment-required fields from a training checkpoint snapshot."""
    snapshot_path = checkpoint_dir / "assets" / g2_config.CHECKPOINT_CONFIG
    payload = g2_config.read_yaml(snapshot_path)
    settings = g2_config.normalize_settings(payload["settings"])

    finetuning: dict[str, Any] = {}
    for module in _FINETUNING_MODULES:
        spec = settings["finetuning"][module]
        if spec["mode"] == "lora":
            finetuning[module] = {
                "mode": "lora",
                "lora": {
                    "rank": int(spec["lora"]["rank"]),
                    "alpha": float(spec["lora"]["alpha"]),
                    "targets": list(spec["lora"]["targets"]),
                    "rslora": bool(spec["lora"]["rslora"]),
                },
            }
        else:
            finetuning[module] = {"mode": spec["mode"]}

    arm = settings["experiment"]["arm"]
    cameras = list(g2_config.selected_cameras(settings))
    img_size = list(settings["data"].get("image_size") or [224, 224])
    step: int | str = int(checkpoint_dir.name) if checkpoint_dir.name.isdecimal() else checkpoint_dir.name

    manifest = {
        "format": BUNDLE_FORMAT,
        "model": {
            "type": "pi05",
            "discrete_state_input": bool(settings["model"]["discrete_state_input"]),
            "input_layout": settings["model"]["input_layout"],
            "finetuning": finetuning,
        },
        "arm": arm,
        "cameras": cameras,
        "image_size": img_size,
        "policy": copy.deepcopy(settings["policy"]),
        "tokenizer": TOKENIZER_RELPATH if include_tokenizer else None,
        "provenance": {
            "experiment_name": settings["experiment"]["name"],
            "step": step,
            "exported_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
    }
    return validate_manifest(manifest)


def export_deploy_bundle(
    checkpoint_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    overwrite: bool = False,
    include_tokenizer: bool = True,
    tokenizer_source: str | Path | None = None,
) -> ExportResult:
    """Export a clean, self-contained deploy bundle from a G2 training checkpoint."""
    src = Path(checkpoint_dir).expanduser().resolve()
    _validate_source_checkpoint(src)

    dst = default_export_output(src) if output_dir is None else Path(output_dir).expanduser().resolve()
    if dst == src or src in dst.parents or dst in src.parents:
        raise ValueError(f"Export output directory ({dst}) must not overlap with source checkpoint ({src})")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Export directory already exists: {dst} (pass --overwrite to replace)")

    snapshot_payload = g2_config.read_yaml(src / "assets" / g2_config.CHECKPOINT_CONFIG)
    norm_stats_src = _find_norm_stats_file(src / "assets", snapshot_payload.get("asset_id"))
    manifest = build_manifest_from_checkpoint(src, include_tokenizer=include_tokenizer)

    tokenizer_src: Path | None = None
    if include_tokenizer:
        if tokenizer_source is not None:
            tokenizer_src = Path(tokenizer_source).expanduser().resolve()
            if not tokenizer_src.is_file():
                raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_src}")
        else:
            tokenizer_src = Path(download.maybe_download(PALIGEMMA_TOKENIZER_URI, gs={"token": "anon"}))

    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)

    backup: Path | None = None
    try:
        staging.mkdir(parents=True)
        (staging / MANIFEST_FILENAME).write_text(
            yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True)
        )
        shutil.copy2(norm_stats_src, staging / NORM_STATS_FILENAME)
        shutil.copytree(src / "params", staging / "params")
        if tokenizer_src is not None:
            tokenizer_dst = staging / TOKENIZER_RELPATH
            tokenizer_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(tokenizer_src, tokenizer_dst)

        if dst.exists():
            backup = dst.parent / f".{dst.name}.bak.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(dst, backup)
        os.replace(staging, dst)
        if backup is not None and backup.exists():
            shutil.rmtree(backup)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        if backup is not None and backup.exists() and not dst.exists():
            os.replace(backup, dst)
        raise

    return ExportResult(
        source_checkpoint=src,
        output_dir=dst,
        manifest=manifest,
        params_bytes=_dir_size_bytes(dst / "params"),
        total_bytes=_dir_size_bytes(dst),
        skipped_train_state_bytes=_dir_size_bytes(src / "train_state"),
        tokenizer_included=include_tokenizer,
    )
