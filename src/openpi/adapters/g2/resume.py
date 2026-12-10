"""Resolve G2 resume metadata once, before data access or model initialization."""

import copy
import json
from pathlib import Path
import sys

from openpi.adapters.g2 import config as g2_config

RUN_FIELDS = {"num_train_steps", "num_workers", "log_interval", "save_interval", "keep_period", "fsdp_devices"}


def latest_checkpoint(checkpoint_dir: Path) -> Path:
    """Select the newest committed checkpoint with model and optimizer metadata."""
    candidates = sorted(
        (path for path in checkpoint_dir.glob("*") if path.is_dir() and path.name.isdecimal()),
        key=lambda path: int(path.name),
        reverse=True,
    )
    required = ("_CHECKPOINT_METADATA", "train_state/_METADATA", "params/_METADATA")
    for checkpoint in candidates:
        if not all((checkpoint / name).is_file() for name in required):
            continue
        metadata = json.loads((checkpoint / "_CHECKPOINT_METADATA").read_text())
        if metadata.get("commit_timestamp_nsecs"):
            return checkpoint
    raise FileNotFoundError(
        f"Resume requires a complete checkpoint in {checkpoint_dir}; no new training was started"
    )


def _mixture_structure(mixture: dict | None) -> dict | None:
    if mixture is None:
        return None
    return {key: mixture.get(key) for key in ("lengths", "plan", "proportions")}


def _source_name(entry: str | dict) -> str:
    return entry if isinstance(entry, str) else entry.get("name", entry["path"])


def _data_semantics(settings: dict) -> dict:
    sources = g2_config.resolve_sources(settings["data"], base_dir=g2_config.PROJECT_ROOT)
    return {
        "is_mixture": "sources" in settings["data"],
        "sources": [
            {
                "name": source["name"],
                "path": source["path"],
                "weight": None if source["weight"] == "auto" else source["weight"],
            }
            for source in sources
        ],
        "cameras": g2_config.selected_cameras(settings),
        "image_size": settings["data"].get("image_size"),
    }


def _warn_mixture_drift(old_settings: dict, current_settings: dict) -> None:
    old_lengths = old_settings["mixture"]["lengths"]
    current_lengths = current_settings["mixture"]["lengths"]
    sources = current_settings["data"].get("sources", [])
    changes = []
    for index, (old_eps, cur_eps) in enumerate(zip(old_lengths, current_lengths, strict=True)):
        if old_eps != cur_eps:
            name = _source_name(sources[index]) if index < len(sources) else f"source[{index}]"
            changes.append(
                f"{name}: episodes {len(old_eps)}->{len(cur_eps)}, samples {sum(old_eps)}->{sum(cur_eps)}"
            )
    detail = "; ".join(changes) if changes else "repeat plan/proportions changed"
    print(
        f"WARNING: Multi-source dataset lengths changed since checkpoint ({detail}); "
        "continuing resume with checkpoint norm_stats and current disk episode plan.",
        file=sys.stderr,
    )


def resolve_resume(settings, extra_args, checkpoint_dir: Path):
    checkpoint = latest_checkpoint(checkpoint_dir)

    saved = g2_config.read_yaml(checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG)
    old = g2_config.normalize_settings(saved["settings"])
    # The layout is resolved by the checkpoint for a resume. It is an internal
    # adapter detail, so users should not need to copy it into a new YAML.
    comparable = copy.deepcopy(settings)
    comparable["model"]["input_layout"] = old["model"]["input_layout"]
    differences = []
    if g2_config.finetuning_modes(old) != g2_config.finetuning_modes(comparable):
        differences.append("finetuning modes")
    if g2_config.model_semantics(old) != g2_config.model_semantics(comparable):
        differences.append("model settings")
    if _data_semantics(old) != _data_semantics(comparable):
        differences.append("data settings")
    if (
        g2_config.policy_semantics(old) != g2_config.policy_semantics(comparable)
        or old["experiment"]["arm"] != comparable["experiment"]["arm"]
    ):
        differences.append("policy semantics")
    state_config = saved.get("training_state_config")
    decay_steps = old["training"]["decay_steps"] or (
        max(30_000, old["training"]["warmup_steps"] + 1) if old["run"]["smoke"] else old["training"]["num_train_steps"]
    )
    if state_config is not None:
        decay_steps = state_config["lr_schedule"]["decay_steps"]
    for key, value in comparable["training"].items():
        if key in RUN_FIELDS:
            continue
        # null means keep the checkpoint's resolved schedule, even when total steps change.
        if key == "decay_steps":
            if value is not None and value != decay_steps:
                differences.append("training.decay_steps")
        elif value != old["training"][key]:
            differences.append(f"training.{key}")
    saved_extra = tuple(saved.get("extra_args", ()))
    if extra_args and tuple(extra_args) != saved_extra:
        differences.append("optimizer/EMA overrides")
    if comparable["wandb"]["project"] != old["wandb"]["project"]:
        differences.append("wandb.project")
    if comparable["run"]["smoke"] != old["run"]["smoke"]:
        differences.append("run.smoke")
    if differences:
        raise ValueError(f"Cannot resume with changed {', '.join(differences)}; use a new experiment.name")
    if comparable["training"]["num_train_steps"] <= int(checkpoint.name):
        raise ValueError(f"Target num_train_steps must exceed checkpoint step {checkpoint.name}")
    saved_asset = saved.get("asset_id") or g2_config.asset_id(old)
    norm_path = checkpoint / "assets" / saved_asset / "norm_stats.json"
    if not norm_path.is_file():
        raise FileNotFoundError(f"Resume requires checkpoint normalization stats: {norm_path}")
    resolved = copy.deepcopy(old)
    if "mixture" in old and "mixture" in comparable:
        if _mixture_structure(old["mixture"]) != _mixture_structure(comparable["mixture"]):
            _warn_mixture_drift(old, comparable)
        resolved["mixture"] = {
            **copy.deepcopy(comparable["mixture"]),
            "asset_id": old["mixture"]["asset_id"],
        }
    resolved["training"].update({key: settings["training"][key] for key in RUN_FIELDS})
    resolved["training"]["decay_steps"] = decay_steps
    resolved["runtime"] = copy.deepcopy(comparable["runtime"])
    resolved["checkpoints"] = copy.deepcopy(comparable["checkpoints"])
    # A migrated run may have a new name to disambiguate old model-specific names.
    resolved["experiment"]["name"] = comparable["experiment"]["name"]
    # Disabling external logging is independent of the training state. Enabling it
    # on a run without a W&B ID is rejected before model initialization by init_wandb.
    resolved["wandb"]["mode"] = comparable["wandb"]["mode"]
    return resolved, saved_extra, checkpoint, state_config
