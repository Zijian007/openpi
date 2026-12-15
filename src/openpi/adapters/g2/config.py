"""G2 YAML settings shared by normalization, training, and checkpoint loading.

Keep imports lightweight: reading/previewing settings must not initialize JAX.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from g2_policy_protocol import protocol
from g2_policy_protocol.contracts import policy as policy_config
from g2_policy_protocol.contracts.dataset import action_label_column
from g2_policy_protocol.processing.dataset_sources import image_size
from g2_policy_protocol.processing.dataset_sources import resolve_sources
from g2_policy_protocol.processing.encoding import action_dimensions, state_width
import yaml

from openpi.adapters.g2 import training_config as training_schema
from openpi.adapters.g2.pi05_inputs import DEFAULT_INPUT_LAYOUT, FLAT_HISTORY, LATEST_IMAGE, VALID_INPUT_LAYOUTS

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_DIR = PROJECT_ROOT / "scripts/g2/configs"
TRAIN_CONFIG_DIR = CONFIG_DIR / "train"
DEPLOY_CONFIG_DIR = CONFIG_DIR / "deploy"
DATASET_PRESET_DIR = CONFIG_DIR / "dataset_preset"
POLICY_PRESET_DIR = CONFIG_DIR / "policy_preset"
FINETUNING_PRESET_DIR = CONFIG_DIR / "finetuning_preset"
LOCAL_CONFIG = CONFIG_DIR / "local.yaml"
DEFAULT_CONFIG = TRAIN_CONFIG_DIR / "default.yaml"
DEFAULT_DEPLOY_CONFIG = DEPLOY_CONFIG_DIR / "g2_pi05.yaml"
CHECKPOINT_CONFIG = "g2_train_config.yaml"
_AUTO_LOCAL = object()
MODEL_CONFIG_NAMES = {
    ("lora", "lora"): "pi05_g2_vr_low_mem",
    ("lora", "full"): "pi05_g2_vr_vlm_lora_action_full",
    ("full", "full"): "pi05_g2_vr",
}

# A single list maps CLI arguments to the YAML fields they override.
CLI_FIELDS = {
    "smoke": ("run", "smoke"),
    "exp_name": ("experiment", "name"),
    "arm": ("experiment", "arm"),
    "data_path": ("data", "path"),
    "data_root": ("data", "root"),
    "action_horizon": ("policy", "timing", "action_horizon"),
    "params_path": ("model", "params_path"),
    "norm": ("normalization", "mode"),
    "max_frames": ("normalization", "max_frames"),
    "checkpoint_base_dir": ("checkpoints", "base_dir"),
    "assets_base_dir": ("checkpoints", "assets_dir"),
    "overwrite": ("checkpoints", "overwrite"),
    "resume": ("checkpoints", "resume"),
    "wandb": ("wandb", "mode"),
    "wandb_project": ("wandb", "project"),
    **{
        key: ("training", key)
        for key in (
            "batch_size",
            "num_workers",
            "num_train_steps",
            "log_interval",
            "save_interval",
            "keep_period",
            "seed",
            "fsdp_devices",
            "peak_lr",
            "warmup_steps",
            "decay_steps",
            "decay_lr",
        )
    },
}

# Default numerical contract consumed by the shared dataset and geometry tools.

POLICY_DEFAULTS = policy_config.resolve_policy(
    {
        "action": {
            "pose": {
                "delta": True,
                "method": "component",
                "reference": {"source": "state", "scope": "chunk"},
            }
        }
    },
    horizon=50,
)

SCHEMA = {
    "experiment": {"name", "arm"},
    "finetuning": {
        module: {"mode": None, "lora": {"rank", "alpha", "targets", "rslora"}}
        for module in ("vision", "language", "action_expert")
    },
    "run": {"smoke"},
    "data": None,
    "policy": None,
    # input_layout is resolved internally from the model adapter/checkpoint;
    # it is intentionally absent from training_config.SOURCE_FIELDS.
    "model": {"discrete_state_input", "params_path", "input_layout"},
    "training": {
        "batch_size",
        "num_workers",
        "num_train_steps",
        "seed",
        "fsdp_devices",
        "log_interval",
        "save_interval",
        "keep_period",
        "peak_lr",
        "warmup_steps",
        "decay_steps",
        "decay_lr",
    },
    "checkpoints": {"base_dir", "assets_dir", "overwrite", "resume"},
    "normalization": {"mode", "max_frames"},
    "runtime": {"gpus", "mem_fraction"},
    "wandb": {"mode", "project"},
}


class _UniqueLoader(yaml.SafeLoader):
    pass


# Treat on/off as strings (W&B modes), and accept scientific notation such as 1e-5.
# Copy resolvers so importing this module never changes PyYAML's global behavior.
_UniqueLoader.yaml_implicit_resolvers = copy.deepcopy(yaml.SafeLoader.yaml_implicit_resolvers)
for _initial, _resolvers in _UniqueLoader.yaml_implicit_resolvers.items():
    _UniqueLoader.yaml_implicit_resolvers[_initial] = [
        (tag, pattern) for tag, pattern in _resolvers if tag != "tag:yaml.org,2002:bool"
    ]
_UniqueLoader.add_implicit_resolver(
    "tag:yaml.org,2002:bool", re.compile(r"^(?:true|false|True|False|TRUE|FALSE)$"), list("tTfF")
)
_UniqueLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float", re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)[eE][+-]?\d+$"), list("-+0123456789.")
)


def _unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        result = yaml.load(stream, Loader=_UniqueLoader)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return result


def _input_layout_for_policy(policy: dict[str, Any]) -> str:
    return FLAT_HISTORY if policy["timing"].get("image_history") == "contact_sheet" else LATEST_IMAGE


def normalize_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Validate a self-contained public checkpoint at its loading boundary."""
    source = copy.deepcopy(settings)
    # Checkpoint snapshots may carry this resolved implementation detail; it is
    # intentionally rejected in user-authored training YAML.
    saved_layout = source.get("model", {}).pop("input_layout", None)
    saved_layout = saved_layout or source.get("resolved", {}).get("input_layout")
    result = training_schema.complete_finetuning(training_schema.to_native(source))
    # Old snapshots keep their original image preprocessing and input layout.
    resolved_layout = saved_layout or "legacy"
    result["model"]["input_layout"] = resolved_layout
    raw_policy = copy.deepcopy(result["policy"])
    if isinstance(raw_policy.get("timing"), dict) and "image_history" not in raw_policy["timing"]:
        history_steps = raw_policy["timing"].get("history_steps", 1)
        if resolved_layout == LATEST_IMAGE:
            raw_policy["timing"]["image_history"] = "latest"
        elif resolved_layout == FLAT_HISTORY or (resolved_layout == "legacy" and history_steps > 1):
            raw_policy["timing"]["image_history"] = "contact_sheet"
        else:
            raw_policy["timing"]["image_history"] = "latest"
    horizon = raw_policy.get("timing", {}).get("action_horizon", 50)
    sample_hz = raw_policy.get("timing", {}).get("sample_hz", 30.0)
    result["policy"] = policy_config.resolve_policy(raw_policy, horizon=horizon, sample_hz=sample_hz)
    validate_settings(result)
    return result


def public_settings(settings: dict[str, Any]) -> dict[str, Any]:
    return training_schema.openpi_snapshot(settings)


def _resolve_preset_path(ref: str, *, directory: Path, config_dir: Path, kind: str) -> Path:
    if not isinstance(ref, str) or not ref.strip():
        raise ValueError(f"{kind} preset must be a nonempty name or YAML path")
    ref = ref.strip()
    is_path = "/" in ref or "\\" in ref or ref.endswith((".yaml", ".yml"))
    if is_path:
        candidate = Path(ref).expanduser()
        if candidate.is_absolute():
            candidates = [candidate]
        else:
            candidates = [(config_dir / candidate).resolve(), (PROJECT_ROOT / candidate).resolve()]
        for path in candidates:
            if path.is_file():
                return path
        raise FileNotFoundError(f"{kind} preset file not found: {ref!r}")
    path = (directory / f"{ref}.yaml").resolve()
    if path.is_file():
        return path
    available = (
        sorted(item.stem for item in directory.glob("*.yaml") if not item.name.endswith(".example.yaml"))
        if directory.is_dir()
        else []
    )
    raise FileNotFoundError(f"Unknown {kind} preset {ref!r}; available in {directory}: {available}")


def resolve_dataset_preset(
    data: dict[str, Any],
    *,
    dataset_preset_dir: Path = DATASET_PRESET_DIR,
    config_dir: Path = CONFIG_DIR,
) -> tuple[dict[str, Any], Path | None]:
    if not isinstance(data, dict) or "preset" not in data:
        return data, None
    if "path" in data or "sources" in data:
        raise ValueError("data.preset cannot be combined with data.path or data.sources")
    preset_path = _resolve_preset_path(
        data["preset"], directory=dataset_preset_dir, config_dir=config_dir, kind="dataset"
    )
    preset = read_yaml(preset_path)
    if "preset" in preset:
        raise ValueError(f"Nested data.preset is not supported in {preset_path}")
    unknown = set(preset) - training_schema.DATASET_PRESET_FIELDS
    if unknown:
        raise ValueError(f"Unknown dataset preset field in {preset_path}: {min(unknown)}")
    if ("sources" in preset) == ("path" in preset):
        raise ValueError(f"Dataset preset {preset_path} must define exactly one of 'sources' or 'path'")
    merged = copy.deepcopy(preset)
    for key, value in data.items():
        if key != "preset":
            merged[key] = copy.deepcopy(value)
    return merged, preset_path


def _resolve_local_config_path(local_config: Any = _AUTO_LOCAL) -> Path | None:
    if local_config is None:
        return None
    if local_config is _AUTO_LOCAL:
        if "G2_LOCAL_CONFIG" in os.environ:
            configured = os.environ["G2_LOCAL_CONFIG"].strip()
            if not configured:
                return None
            candidate = Path(configured).expanduser()
            path = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"G2_LOCAL_CONFIG file not found: {path}")
            return path
        return LOCAL_CONFIG.resolve() if LOCAL_CONFIG.is_file() else None
    candidate = Path(local_config).expanduser()
    path = candidate.resolve() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Local config file not found: {path}")
    return path


def _expand_authoring_yaml(
    source: dict[str, Any],
    *,
    config_dir: Path,
    dataset_preset_dir: Path = DATASET_PRESET_DIR,
    policy_preset_dir: Path = POLICY_PRESET_DIR,
    finetuning_preset_dir: Path = FINETUNING_PRESET_DIR,
) -> tuple[dict[str, Any], Path | None, Path | None, Path | None, bool, bool]:
    expanded = training_schema.normalize_compact_layout(source)
    dataset_preset_path = None
    policy_preset_path = None
    finetuning_preset_path = None
    policy_replaced = False
    finetuning_replaced = False
    if isinstance(expanded.get("data"), dict) and "preset" in expanded["data"]:
        expanded["data"], dataset_preset_path = resolve_dataset_preset(
            expanded["data"], dataset_preset_dir=dataset_preset_dir, config_dir=config_dir
        )
    if isinstance(expanded.get("policy"), dict) and "preset" in expanded["policy"]:
        def _load_policy_preset(ref: str) -> tuple[dict[str, Any], Path]:
            preset_path = _resolve_preset_path(
                ref, directory=policy_preset_dir, config_dir=config_dir, kind="policy"
            )
            return read_yaml(preset_path), preset_path

        expanded["policy"], policy_preset_path = training_schema.expand_policy(
            expanded["policy"], preset_loader=_load_policy_preset
        )
        policy_replaced = True
    if "finetuning" in expanded:
        def _load_finetuning_preset(ref: str) -> tuple[dict[str, Any], Path]:
            preset_path = _resolve_preset_path(
                ref, directory=finetuning_preset_dir, config_dir=config_dir, kind="finetuning"
            )
            return read_yaml(preset_path), preset_path

        expanded["finetuning"], finetuning_preset_path = training_schema.expand_finetuning(
            expanded["finetuning"], preset_loader=_load_finetuning_preset
        )
        finetuning_replaced = finetuning_preset_path is not None
    return (
        expanded,
        dataset_preset_path,
        policy_preset_path,
        finetuning_preset_path,
        policy_replaced,
        finetuning_replaced,
    )


def _apply_experiment_overrides(
    raw: dict[str, Any],
    override: dict[str, Any],
    *,
    policy_replaced: bool,
    finetuning_replaced: bool,
) -> None:
    remaining = copy.deepcopy(override)
    if "data" in remaining:
        override_data = remaining["data"]
        if "sources" in override_data or "path" in override_data:
            raw["data"].pop("path" if "sources" in override_data else "sources", None)
            raw["data"].update(override_data)
            remaining.pop("data")
        elif "image_size" in override_data:
            raw["data"]["image_size"] = override_data["image_size"]
    if policy_replaced and "policy" in remaining:
        raw["policy"] = remaining.pop("policy")
    if finetuning_replaced and "finetuning" in remaining:
        raw["finetuning"] = remaining.pop("finetuning")
    policy_config.merge(raw, remaining)


def load_settings_with_layers(
    path: Path = DEFAULT_CONFIG,
    *,
    local_config: Any = _AUTO_LOCAL,
) -> tuple[dict[str, Any], dict[str, str | None]]:
    default_yaml, default_dataset, default_policy_preset, default_finetuning_preset, _, _ = _expand_authoring_yaml(
        read_yaml(DEFAULT_CONFIG), config_dir=DEFAULT_CONFIG.parent
    )
    raw = training_schema.complete_finetuning(training_schema.to_native(default_yaml))
    # Ensure canonical 4-branch policy defaults even when default.yaml uses legacy keys.
    default_horizon = raw["policy"]["timing"]["action_horizon"]
    default_hz = raw["policy"]["timing"]["sample_hz"]
    raw["policy"] = policy_config.resolve_policy(raw["policy"], horizon=default_horizon, sample_hz=default_hz)
    raw["model"]["input_layout"] = _input_layout_for_policy(raw["policy"])

    layers: dict[str, str | None] = {
        "default": str(DEFAULT_CONFIG.resolve()),
        "local": None,
        "experiment": None,
        "dataset_preset": str(default_dataset) if default_dataset else None,
        "policy_preset": str(default_policy_preset) if default_policy_preset else None,
        "finetuning_preset": str(default_finetuning_preset) if default_finetuning_preset else None,
    }

    local_path = _resolve_local_config_path(local_config)
    if local_path is not None:
        local_raw = training_schema.validate_local_config(read_yaml(local_path))
        policy_config.merge(raw, training_schema.to_native(local_raw))
        layers["local"] = str(local_path)

    explicit_discrete_state = False
    resolved_path = Path(path).resolve()
    if resolved_path != DEFAULT_CONFIG.resolve():
        layers["experiment"] = str(resolved_path)
        (
            exp_yaml,
            dataset_preset_path,
            policy_preset_path,
            finetuning_preset_path,
            policy_replaced,
            finetuning_replaced,
        ) = _expand_authoring_yaml(read_yaml(resolved_path), config_dir=resolved_path.parent)
        if dataset_preset_path is not None:
            layers["dataset_preset"] = str(dataset_preset_path)
        if policy_preset_path is not None:
            layers["policy_preset"] = str(policy_preset_path)
        if finetuning_preset_path is not None:
            layers["finetuning_preset"] = str(finetuning_preset_path)
        explicit_discrete_state = isinstance(exp_yaml.get("model"), dict) and "discrete_state_input" in exp_yaml["model"]
        override = training_schema.experiment_to_native(exp_yaml)
        _apply_experiment_overrides(
            raw,
            override,
            policy_replaced=policy_replaced,
            finetuning_replaced=finetuning_replaced,
        )

    raw = training_schema.complete_finetuning(raw)
    # Automatically disable discrete_state_input for 0-D vision-only state unless the experiment explicitly requested true.
    if state_dimension(raw) == 0 and not explicit_discrete_state:
        raw["model"]["discrete_state_input"] = False
    # New experiments derive input_layout directly from policy.timing.image_history.
    # Legacy checkpoints keep their explicitly recorded input_layout via normalize_settings().
    raw["model"]["input_layout"] = _input_layout_for_policy(raw["policy"])
    return raw, layers


def load_settings(path: Path = DEFAULT_CONFIG, *, local_config: Any = _AUTO_LOCAL) -> dict[str, Any]:
    settings, _ = load_settings_with_layers(path, local_config=local_config)
    return settings


def resolve_settings(settings: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(settings)
    overrides = dict(overrides)
    if "sources" in settings["data"] and any(key in overrides for key in ("data_path", "data_root")):
        raise ValueError("For data.sources, set paths in YAML; --data-path and --data-root are not supported")
    for module in ("vision", "language", "action_expert"):
        if f"{module}_mode" in overrides:
            result["finetuning"][module]["mode"] = overrides.pop(f"{module}_mode")
    if overrides.get("smoke", result["run"]["smoke"]):
        if result["training"]["decay_steps"] is None:
            # Keep the selected experiment's LR schedule while shortening its run.
            result["training"]["decay_steps"] = max(
                result["training"]["num_train_steps"], result["training"]["warmup_steps"] + 1
            )
        result["training"].update(batch_size=1, num_train_steps=20)
        result["experiment"]["name"] = ""  # keep smoke checkpoints out of the regular experiment
    for key, value in overrides.items():
        if key in CLI_FIELDS:
            target = result
            *parents, field = CLI_FIELDS[key]
            for parent in parents:
                target = target[parent]
            target[field] = value
    if result["checkpoints"]["resume"]:
        result["checkpoints"]["overwrite"] = False
    validate_settings(result)
    return result


def cameras_for_arm(arm: str, cameras: list | tuple | None = None) -> tuple[str, ...]:
    available = protocol.cameras_for_arm(arm)
    selected = available if cameras is None else tuple(cameras)
    if len(set(selected)) != len(selected) or not set(selected) <= set(available):
        raise ValueError(f"cameras must be unique names from {available} for arm={arm}, got {selected!r}")
    return selected


def needs_joint_state(policy: dict[str, Any]) -> bool:
    return policy_config.uses_kind(policy, "joint")


def selected_cameras(settings: dict[str, Any]) -> tuple[str, ...]:
    return cameras_for_arm(settings["experiment"]["arm"], settings["data"].get("cameras"))


def asset_id(settings):
    if "sources" not in settings["data"]:
        return resolve_sources(settings["data"], base_dir=PROJECT_ROOT)[0]["repo_id"]
    if "mixture" not in settings:
        raise ValueError(
            "Multi-source training needs resolved mixture metadata; run scripts/g2/train/train_pipeline.sh"
        )
    return settings["mixture"]["asset_id"]


def training_config_name(settings: dict[str, Any]) -> str:
    modes = finetuning_modes(settings)
    name = MODEL_CONFIG_NAMES.get(
        (modes["language"], modes["action_expert"]),
        f"pi05_g2_vr_vision_{modes['vision']}_language_{modes['language']}_action_{modes['action_expert']}",
    )
    arm = settings["experiment"]["arm"]
    return name if arm == "both" else f"{name}_{arm}"


def run_dir(settings: dict[str, Any]) -> Path:
    return Path(settings["checkpoints"]["base_dir"]) / settings["experiment"]["name"]


def checkpoint_dir(settings: dict[str, Any]) -> Path:
    return run_dir(settings) / "checkpoints"


def normalization_signature(settings: dict[str, Any]) -> dict:
    sources = resolve_sources(settings["data"], base_dir=PROJECT_ROOT)
    return {
        "data_path": None if "sources" in settings["data"] else sources[0]["path"],
        "arm": settings["experiment"]["arm"],
        "policy": policy_semantics(settings),
        "cameras": list(selected_cameras(settings)),
        "max_frames": settings["normalization"]["max_frames"],
        **({"mixture": settings["mixture"]} if "mixture" in settings else {}),
        **({"image_size": settings["data"]["image_size"]} if "image_size" in settings["data"] else {}),
    }


def normalization_cache_dir(settings: dict[str, Any]) -> Path:
    signature = json.dumps(normalization_signature(settings), sort_keys=True, separators=(",", ":"))
    fingerprint = hashlib.sha256(signature.encode()).hexdigest()[:16]
    return Path(settings["checkpoints"]["assets_dir"]) / fingerprint


def _validate_fields(value, schema, path="settings"):
    if not isinstance(value, dict) or value.keys() != schema.keys():
        raise ValueError(f"{path} fields must be {sorted(schema)}")
    for key, fields in schema.items():
        if isinstance(fields, dict):
            _validate_fields(value[key], fields, f"{path}.{key}")
        elif isinstance(fields, set) and (not isinstance(value[key], dict) or value[key].keys() != fields):
            raise ValueError(f"{path}.{key} fields must be {sorted(fields)}")


def validate_settings(settings: dict[str, Any]) -> None:
    schema = SCHEMA | ({"mixture": None} if "mixture" in settings else {})
    _validate_fields(settings, schema)
    resolve_sources(settings["data"], base_dir=PROJECT_ROOT)
    size = image_size(settings["data"])
    if size is not None and size != (224, 224):
        raise ValueError("OpenPI Pi05 requires data.image_size: [224, 224]")
    policy_config.validate_policy(settings["policy"])
    if settings["model"]["input_layout"] not in VALID_INPUT_LAYOUTS:
        raise ValueError(f"model.input_layout must be one of {VALID_INPUT_LAYOUTS}")
    dim = state_dimension(settings)
    if dim > 0 and not settings["model"]["discrete_state_input"]:
        raise ValueError(
            "Pi0.5 has no continuous state token; enabled policy.state branches require model.discrete_state_input: true"
        )
    if dim == 0 and settings["model"]["discrete_state_input"]:
        raise ValueError("Vision-only state (all policy.state branches disabled) requires model.discrete_state_input: false")

    def choice(section, key, choices):
        value = settings[section][key]
        if value not in choices:
            raise ValueError(f"{section}.{key} must be one of {choices}, got {value!r}")

    for module, spec in settings["finetuning"].items():
        mode, options = spec["mode"], spec["lora"]
        path = f"finetuning.{module}"
        if mode not in ("frozen", "lora", "full"):
            raise ValueError(f"{path}.mode must be frozen, lora or full")
        if mode != "lora":
            continue
        if type(options["rank"]) is not int or options["rank"] <= 0:
            raise ValueError(f"{path}.lora.rank must be a positive integer")
        if type(options["alpha"]) not in (int, float) or not math.isfinite(options["alpha"]) or options["alpha"] <= 0:
            raise ValueError(f"{path}.lora.alpha must be a positive finite number")
        if type(options["rslora"]) is not bool:
            raise ValueError(f"{path}.lora.rslora must be a YAML boolean")
        targets = options["targets"]
        allowed = ("attention",) if module == "vision" else ("attention", "ffn")
        if (
            not isinstance(targets, list)
            or not targets
            or any(not isinstance(target, str) or target not in allowed for target in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(f"{path}.lora.targets must be a nonempty list of unique values from {allowed}")
    if all(mode == "frozen" for mode in finetuning_modes(settings).values()):
        raise ValueError("At least one finetuning module must be trainable")
    if type(settings["run"]["smoke"]) is not bool:
        raise ValueError("run.smoke must be a YAML boolean")
    choice("experiment", "arm", ("both", "left", "right"))
    choice("normalization", "mode", ("auto", "force", "skip"))
    choice("wandb", "mode", ("auto", "on", "off"))
    for section, key in (
        ("checkpoints", "overwrite"),
        ("checkpoints", "resume"),
        ("model", "discrete_state_input"),
    ):
        if type(settings[section][key]) is not bool:
            raise ValueError(f"{section}.{key} must be a YAML boolean (true/false)")
    for section, key, allow_zero, nullable in (
        *(
            ("training", key, key in ("num_workers", "seed", "warmup_steps"), key in ("keep_period", "decay_steps"))
            for key in (
                "batch_size",
                "num_workers",
                "num_train_steps",
                "seed",
                "fsdp_devices",
                "log_interval",
                "save_interval",
                "keep_period",
                "warmup_steps",
                "decay_steps",
            )
        ),
        ("normalization", "max_frames", False, True),
    ):
        value = settings[section][key]
        if value is None and nullable:
            continue
        if type(value) is not int or value < (0 if allow_zero else 1):
            raise ValueError(f"{section}.{key} must be {'nonnegative' if allow_zero else 'positive'} integer")
    for key in ("peak_lr", "decay_lr"):
        value = settings["training"][key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"training.{key} must be a positive number (e.g. 2.5e-5)")
    fraction = settings["runtime"]["mem_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("runtime.mem_fraction must be in (0, 1]")
    gpus = settings["runtime"]["gpus"]
    if (
        not isinstance(gpus, list)
        or not gpus
        or any(type(gpu) is not int or gpu < 0 for gpu in gpus)
        or len(set(gpus)) != len(gpus)
    ):
        raise ValueError("runtime.gpus must be a nonempty list of unique nonnegative GPU IDs")
    for section, key in (
        ("model", "params_path"),
        ("checkpoints", "base_dir"),
        ("checkpoints", "assets_dir"),
        ("wandb", "project"),
    ):
        if not isinstance(settings[section][key], str) or not settings[section][key].strip():
            raise ValueError(f"{section}.{key} must be a nonempty string (quote GPU IDs)")
    name = settings["experiment"]["name"]
    if not isinstance(name, str) or (name and (name in (".", "..") or "/" in name or "\\" in name)):
        raise ValueError("experiment.name must be a directory name, or an empty string for an automatic name")
    cameras = settings["data"].get("cameras")
    if cameras is not None and (not isinstance(cameras, list) or any(not isinstance(item, str) for item in cameras)):
        raise ValueError("data.cameras must be null or a list of camera names")
    selected_cameras(settings)
    decay_steps = settings["training"]["decay_steps"] or settings["training"]["num_train_steps"]
    # Smoke deliberately runs only a few updates of the normal schedule.
    if (not settings["run"]["smoke"] or settings["training"]["decay_steps"] is not None) and decay_steps <= settings[
        "training"
    ]["warmup_steps"]:
        raise ValueError("training.decay_steps (or num_train_steps) must exceed warmup_steps")


def build_train_config(
    settings: dict[str, Any],
    extra_args: tuple[str, ...] = (),
    *,
    resume_checkpoint: Path | None = None,
    resume_training: dict | None = None,
    saved_asset_id: str | None = None,
):
    """Build exactly the same TrainConfig for both stages and for inference."""
    from openpi.adapters.g2 import presets
    from openpi.models.pi0_config import LoRAOptions
    from openpi.training import optimizer
    from openpi.training import weight_loaders

    name = training_config_name(settings)
    arm = settings["experiment"]["arm"]
    # Native model variants and masks come only from the explicit module modes.
    base = presets.base_config(arm)
    train = settings["training"]
    policy = settings["policy"]
    modes = finetuning_modes(settings)
    adapters = {
        f"{module}_lora": LoRAOptions(
            rank=spec["lora"]["rank"],
            alpha=spec["lora"]["alpha"],
            targets=tuple(spec["lora"]["targets"]),
            rslora=spec["lora"]["rslora"],
        )
        if spec["mode"] == "lora"
        else None
        for module, spec in settings["finetuning"].items()
    }
    model = dataclasses.replace(
        base.model,
        paligemma_variant="gemma_2b_lora" if modes["language"] == "lora" else "gemma_2b",
        action_expert_variant="gemma_300m_lora" if modes["action_expert"] == "lora" else "gemma_300m",
        action_horizon=policy["timing"]["action_horizon"],
        discrete_state_input=settings["model"]["discrete_state_input"],
        **adapters,
        max_token_len=max(base.model.max_token_len, 6 * state_dimension(settings) + 96)
        if state_dimension(settings) > 32
        else base.model.max_token_len,
    )
    sources = resolve_sources(settings["data"], base_dir=PROJECT_ROOT)
    asset = saved_asset_id or asset_id(settings)
    data = dataclasses.replace(
        base.data,
        repo_id=asset,
        sources=sources if "sources" in settings["data"] else None,
        data_root=sources[0]["path"] if "sources" not in settings["data"] else None,
        mixture=settings.get("mixture"),
        seed=train["seed"],
        assets=dataclasses.replace(base.data.assets, asset_id=asset),
        policy=copy.deepcopy(policy),
        cameras=selected_cameras(settings),
        input_layout=settings["model"]["input_layout"],
    )
    # Preserve the normal warmup/decay schedule in a 20-step smoke run.
    decay_steps = train["decay_steps"] or (
        max(30_000, train["warmup_steps"] + 1) if settings["run"]["smoke"] else train["num_train_steps"]
    )
    metadata = {
        **base.policy_metadata,
        "action_horizon": model.action_horizon,
        "policy_hz": policy["timing"]["sample_hz"] / policy["timing"]["stride_steps"],
        "policy_contract": copy.deepcopy(policy),
    }
    config = dataclasses.replace(
        base,
        name=name,
        model=model,
        freeze_filter=presets.finetuning_filter(model, modes),
        ema_decay=None if "lora" in (modes["language"], modes["action_expert"]) else base.ema_decay,
        data=data,
        exp_name=settings["experiment"]["name"],
        weight_loader=weight_loaders.CheckpointWeightLoader(settings["model"]["params_path"]),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=train["warmup_steps"],
            peak_lr=train["peak_lr"],
            decay_steps=decay_steps,
            decay_lr=train["decay_lr"],
        ),
        **{
            key: train[key]
            for key in (
                "batch_size",
                "num_workers",
                "num_train_steps",
                "log_interval",
                "save_interval",
                "keep_period",
                "seed",
                "fsdp_devices",
            )
        },
        assets_base_dir=str(normalization_cache_dir(settings)),
        checkpoint_base_dir=settings["checkpoints"]["base_dir"],
        overwrite=settings["checkpoints"]["overwrite"],
        resume=settings["checkpoints"]["resume"],
        wandb_enabled=settings["wandb"]["mode"] == "on"
        or (settings["wandb"]["mode"] == "auto" and not settings["run"]["smoke"]),
        project_name=settings["wandb"]["project"],
        policy_metadata=metadata,
    )
    if extra_args:
        import tyro

        # Parse only the advertised advanced fields. Traversing the entire TrainConfig
        # also visits adapter datasets and their policy dicts, which aren't CLI types.
        advanced_type = dataclasses.make_dataclass(
            "AdvancedOverrides", [("optimizer", type(config.optimizer)), ("ema_decay", float | None)]
        )
        advanced = tyro.cli(
            advanced_type, default=advanced_type(config.optimizer, config.ema_decay), args=list(extra_args)
        )
        config = dataclasses.replace(config, optimizer=advanced.optimizer, ema_decay=advanced.ema_decay)
    if resume_training is not None:
        config = dataclasses.replace(
            config,
            optimizer=dataclasses.replace(config.optimizer, **resume_training["optimizer"]),
            ema_decay=resume_training["ema_decay"],
            lr_schedule=dataclasses.replace(config.lr_schedule, **resume_training["lr_schedule"]),
        )
    if resume_checkpoint is not None:
        config = dataclasses.replace(
            config,
            resume_step=int(resume_checkpoint.name),
            data=dataclasses.replace(
                config.data,
                assets=dataclasses.replace(
                    config.data.assets,
                    assets_dir=str(resume_checkpoint / "assets"),
                ),
            ),
        )
    snapshot = public_settings(settings)
    return dataclasses.replace(
        config,
        checkpoint_assets={
            CHECKPOINT_CONFIG: yaml.safe_dump(
                {
                    "settings": snapshot,
                    "extra_args": list(extra_args),
                    "asset_id": asset,
                    "training_state_config": {
                        "optimizer": dataclasses.asdict(config.optimizer),
                        "ema_decay": config.ema_decay,
                        "lr_schedule": dataclasses.asdict(config.lr_schedule),
                    },
                },
                sort_keys=False,
            )
        },
    )


def validate_extra_args(extra_args: tuple[str, ...]) -> None:
    """Keep structural overrides out of the optimizer/EMA-only advanced CLI."""
    if any(arg.startswith("--") and not arg.startswith(("--optimizer.", "--ema-decay")) for arg in extra_args):
        raise ValueError("Configure model/data/training in YAML; '--' only accepts optimizer/EMA overrides")


def policy_semantics(settings: dict[str, Any]) -> dict[str, Any]:
    """Numerical input/label semantics; disabled branches do not affect statistics or resume."""
    policy = copy.deepcopy(settings["policy"])
    for group in ("state", "action"):
        policy[group] = {kind: spec for kind, spec in policy[group].items() if spec["enabled"]}
    return policy


def finetuning_modes(settings: dict[str, Any]) -> dict[str, str]:
    return {module: spec["mode"] for module, spec in settings["finetuning"].items()}


def model_semantics(settings: dict[str, Any]) -> dict[str, Any]:
    model = copy.deepcopy(settings["model"])
    model["lora"] = {
        module: {**copy.deepcopy(spec["lora"]), "targets": sorted(spec["lora"]["targets"])}
        for module, spec in settings["finetuning"].items()
        if spec["mode"] == "lora"
    }
    return model


def state_dimension(settings):
    return state_width(settings["policy"], settings["experiment"]["arm"])


def describe_policy(settings: dict[str, Any]) -> dict[str, Any]:
    """Derived dimensions and timestamps, without loading model dependencies."""
    policy = settings["policy"]
    timing = policy["timing"]
    action_dim, _ = action_dimensions(policy, settings["experiment"]["arm"])
    first = timing["target_offset_steps"]
    last = first + (timing["action_horizon"] - 1) * timing["stride_steps"]
    columns = [f"state.{kind}" for kind in ("pose", "joint") if policy_config.state_uses_kind(policy, kind)]
    return {
        "state": copy.deepcopy(policy["state"]),
        "state_column": "none" if not columns else (columns[0] if len(columns) == 1 else columns),
        "state_dim": state_dimension(settings),
        "label_column": action_label_column(policy),
        "action_dim": action_dim,
        "prediction_shape": [timing["action_horizon"], action_dim],
        "target_offsets_steps": [first, last],
        "last_target_time_seconds": last / timing["sample_hz"],
        "action_sample_hz": timing["sample_hz"] / timing["stride_steps"],
        "action": copy.deepcopy(policy["action"]),
        "gripper_encoding": "absolute_close_ratio",
    }
