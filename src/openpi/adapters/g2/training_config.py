"""G2 training YAML and checkpoint snapshots; no model/framework imports.

There is no format version: unknown fields are rejected, and a field whose
meaning changes gets a new name.
"""

import copy

# Files written before the version fields were dropped still carry exactly these values.
LEGACY_FIELDS = {"schema_version": 8, "backend": "openpi"}
LORA_DEFAULTS = {
    "vision": {"rank": 16, "alpha": 16.0, "targets": ["attention"], "rslora": False},
    "language": {"rank": 16, "alpha": 16.0, "targets": ["attention", "ffn"], "rslora": False},
    "action_expert": {"rank": 32, "alpha": 32.0, "targets": ["attention", "ffn"], "rslora": False},
}
FINETUNING_PRESETS = {
    "full": {
        "vision": {"mode": "full"},
        "language": {"mode": "full"},
        "action_expert": {"mode": "full"},
    },
    "vlm_lora": {
        "vision": {"mode": "lora"},
        "language": {"mode": "lora"},
        "action_expert": {"mode": "full"},
    },
    "llm_lora": {
        "vision": {"mode": "frozen"},
        "language": {"mode": "lora"},
        "action_expert": {"mode": "full"},
    },
    "action_only": {
        "vision": {"mode": "frozen"},
        "language": {"mode": "frozen"},
        "action_expert": {"mode": "full"},
    },
    "low_mem": {
        "vision": {"mode": "lora"},
        "language": {"mode": "lora"},
        "action_expert": {"mode": "lora"},
    },
}
FINETUNING_FIELDS = {module: {"mode": None, "lora": {"rank", "alpha", "targets", "rslora"}} for module in LORA_DEFAULTS}
LOCAL_CONFIG_FIELDS = {
    "runtime": {"gpus", "fsdp_devices", "mem_fraction"},
    "data": {"root"},
    "checkpoints": {"base_dir", "assets_dir"},
    "training": {"num_workers"},
    "logging": {"wandb": {"project"}},
}
DATASET_PRESET_FIELDS = {"sources", "repo_id", "root", "cameras", "image_size"}
POLICY_COORDINATES_DEFAULTS = {
    "parent_frame": "base_link",
    "ee_frame": "flange",
    "rotation": "rot6d",
    "flange_to_tcp": None,
}
POLICY_TIMING_DEFAULTS = {
    "sample_hz": 30.0,
    "history_steps": 1,
    "action_horizon": 50,
    "target_offset_steps": 0,
    "stride_steps": 1,
}

SOURCE_FIELDS = {
    "experiment": None,
    "runtime": {"gpus", "fsdp_devices", "mem_fraction"},
    "model": {"type": None, "pretrained_path": None, "discrete_state_input": None, "finetuning": FINETUNING_FIELDS},
    "finetuning": FINETUNING_FIELDS,
    "data": None,
    "training": {
        "batch_size": None,
        "steps": None,
        "seed": None,
        "num_workers": None,
        "smoke": None,
        "save_interval": None,
        "keep_period": None,
        "log_interval": None,
        "lr_schedule": {"peak_lr", "warmup_steps", "decay_steps", "decay_lr"},
    },
    "checkpoints": {"base_dir", "assets_dir", "resume", "overwrite", "save_interval", "keep_period"},
    "normalization": {"mode", "max_frames"},
    "logging": {"log_interval": None, "wandb": {"mode", "project"}},
    "policy": None,
    # Computed by the mixture planner; persisted for self-contained snapshots.
    "resolved": {
        "mixture": {"asset_id", "fingerprint", "proportions", "plan", "lengths"},
        "input_layout": None,
    },
}

# Public path -> native path. Native TrainConfig/resume semantics stay unchanged.
V8_PATHS = {
    **{(name,): (name,) for name in ("experiment", "finetuning", "data", "normalization", "policy")},
    **{("runtime", key): ("runtime", key) for key in ("gpus", "mem_fraction")},
    ("runtime", "fsdp_devices"): ("training", "fsdp_devices"),
    ("model", "pretrained_path"): ("model", "params_path"),
    ("model", "discrete_state_input"): ("model", "discrete_state_input"),
    **{("training", key): ("training", key) for key in ("batch_size", "seed", "num_workers")},
    ("training", "steps"): ("training", "num_train_steps"),
    ("training", "smoke"): ("run", "smoke"),
    **{
        ("training", "lr_schedule", key): ("training", key)
        for key in ("peak_lr", "warmup_steps", "decay_steps", "decay_lr")
    },
    **{("checkpoints", key): ("checkpoints", key) for key in ("base_dir", "assets_dir", "resume", "overwrite")},
    **{("checkpoints", key): ("training", key) for key in ("save_interval", "keep_period")},
    ("logging", "log_interval"): ("training", "log_interval"),
    ("logging", "wandb"): ("wandb",),
    ("resolved", "mixture"): ("mixture",),
    ("resolved", "input_layout"): ("model", "input_layout"),
}
# Compact 5-section authoring aliases -> canonical public path (must not collide with canonical key in same YAML).
COMPACT_ALIASES = (
    (("model", "finetuning"), ("finetuning",)),
    (("training", "save_interval"), ("checkpoints", "save_interval")),
    (("training", "keep_period"), ("checkpoints", "keep_period")),
    (("training", "log_interval"), ("logging", "log_interval")),
    (("data", "normalization"), ("normalization",)),
)
_MISSING = object()


def _validate_fields(value, schema, path):
    if not isinstance(value, dict):
        raise TypeError(f"{path} must be a YAML mapping")
    unknown = value.keys() - schema.keys() if isinstance(schema, dict) else value.keys() - schema
    if unknown:
        raise ValueError(f"Unknown YAML field: {path}.{min(unknown)}")
    if isinstance(schema, dict):
        for key, child in schema.items():
            if child is not None and key in value:
                _validate_fields(value[key], child, f"{path}.{key}")


def _get(tree, path):
    for key in path:
        if not isinstance(tree, dict) or key not in tree:
            return _MISSING
        tree = tree[key]
    return tree


def _put(tree, path, value):
    for key in path[:-1]:
        tree = tree.setdefault(key, {})
    tree[path[-1]] = copy.deepcopy(value)


def without_legacy_fields(source):
    """Drop the old schema_version/backend fields; any other value is an unsupported config."""
    for key, expected in LEGACY_FIELDS.items():
        if key in source and source[key] != expected:
            raise ValueError(f"Unsupported legacy config ({key}: {source[key]!r}); use the current OpenPI G2 layout")
    return {key: value for key, value in source.items() if key not in LEGACY_FIELDS}


def validate_local_config(source):
    """Validate machine-local environment overrides (paths, GPUs, workers, W&B project)."""
    if not isinstance(source, dict):
        raise TypeError("local config must be a YAML mapping")
    _validate_fields(source, LOCAL_CONFIG_FIELDS, "local")
    return copy.deepcopy(source)


def expand_finetuning(value):
    """Expand a finetuning preset string or {preset, ...overrides} mapping into module specs."""
    if isinstance(value, str):
        if value not in FINETUNING_PRESETS:
            raise ValueError(
                f"Unknown finetuning preset {value!r}; choose from {sorted(FINETUNING_PRESETS)}"
            )
        return copy.deepcopy(FINETUNING_PRESETS[value])
    if not isinstance(value, dict):
        raise TypeError("settings.finetuning must be a preset name or YAML mapping")
    if "preset" not in value:
        return copy.deepcopy(value)
    preset = value["preset"]
    if not isinstance(preset, str) or preset not in FINETUNING_PRESETS:
        raise ValueError(
            f"Unknown finetuning preset {preset!r}; choose from {sorted(FINETUNING_PRESETS)}"
        )
    result = copy.deepcopy(FINETUNING_PRESETS[preset])
    for key, override in value.items():
        if key == "preset":
            continue
        if key not in LORA_DEFAULTS:
            raise ValueError(f"Unknown YAML field: settings.finetuning.{key}")
        if not isinstance(override, dict):
            raise TypeError(f"settings.finetuning.{key} must be a YAML mapping")
        for subkey, subval in override.items():
            if subkey == "lora" and isinstance(subval, dict):
                result[key].setdefault("lora", {}).update(copy.deepcopy(subval))
            else:
                result[key][subkey] = copy.deepcopy(subval)
    return result


def _policy_branch_defaults(group, kind):
    branch = {
        "enabled": False,
        "delta": False,
        "method": None,
        "reference": {"source": None, "scope": None},
    }
    if kind == "pose":
        branch["coordinates"] = copy.deepcopy(POLICY_COORDINATES_DEFAULTS)
    if group == "action":
        branch["quantity"] = "pose" if kind == "pose" else "position"
        branch["source"] = "action"
    return branch


def base_policy_dict():
    """Complete canonical policy skeleton with all branches disabled by default."""
    return {
        "state": {kind: _policy_branch_defaults("state", kind) for kind in ("joint", "pose")},
        "action": {kind: _policy_branch_defaults("action", kind) for kind in ("joint", "pose")},
        "timing": copy.deepcopy(POLICY_TIMING_DEFAULTS),
    }


def merge_policy(base, override, path="policy"):
    """Merge partial policy leaves while clearing method/reference when delta is turned off."""
    if not isinstance(override, dict):
        raise ValueError(f"{path} must be a YAML mapping")
    for key, value in override.items():
        name = f"{path}.{key}"
        if key not in base:
            raise ValueError(f"Unknown YAML field: {name}")
        if isinstance(base[key], dict):
            merge_policy(base[key], value, name)
        else:
            base[key] = copy.deepcopy(value)
    if (
        path in ("policy.state.joint", "policy.state.pose", "policy.action.joint", "policy.action.pose")
        and override.get("delta") is False
    ):
        if "reference" not in override:
            base["reference"] = dict.fromkeys(base["reference"])
        if "method" not in override:
            base["method"] = None


def expand_policy(value, *, preset_loader=None):
    """Expand policy.preset from an external preset YAML and apply inline overrides.

    Returns (expanded_policy_dict, preset_path_or_None).
    """
    if not isinstance(value, dict):
        raise TypeError("settings.policy must be a YAML mapping")
    if "preset" not in value:
        return copy.deepcopy(value), None
    preset_ref = value["preset"]
    if not isinstance(preset_ref, str) or not preset_ref.strip():
        raise ValueError("settings.policy.preset must be a nonempty preset name or YAML path")
    if preset_loader is None:
        raise ValueError("Policy preset loading requires a preset_loader")
    preset_raw, preset_path = preset_loader(preset_ref)
    if not isinstance(preset_raw, dict):
        raise TypeError(f"Policy preset must be a YAML mapping: {preset_path}")
    if "preset" in preset_raw:
        raise ValueError(f"Nested policy.preset is not supported in {preset_path}")
    expanded = base_policy_dict()
    merge_policy(expanded, preset_raw, "policy")
    overrides = {key: val for key, val in value.items() if key != "preset"}
    if overrides:
        merge_policy(expanded, overrides, "policy")
    return expanded, preset_path


def _pop_path(tree, path):
    parent = tree
    for key in path[:-1]:
        if not isinstance(parent, dict) or key not in parent:
            return _MISSING
        parent = parent[key]
    if not isinstance(parent, dict) or path[-1] not in parent:
        return _MISSING
    value = parent.pop(path[-1])
    if len(path) > 1 and not parent:
        tree.pop(path[0], None)
    return value


def normalize_compact_layout(source):
    """Fold compact 5-section fields (model.finetuning, training.*_interval, data.normalization) into canonical paths."""
    result = copy.deepcopy(source)
    for compact_path, canonical_path in COMPACT_ALIASES:
        compact_value = _get(result, compact_path)
        if compact_value is _MISSING:
            continue
        if _get(result, canonical_path) is not _MISSING:
            raise ValueError(
                f"Specify {'.'.join(compact_path)} or {'.'.join(canonical_path)}, not both"
            )
        _pop_path(result, compact_path)
        _put(result, canonical_path, compact_value)
    return result


def to_native(source):
    """Translate explicit public fields, without inserting inherited defaults."""
    if not isinstance(source, dict):
        raise TypeError("settings must be a YAML mapping")
    source = normalize_compact_layout(without_legacy_fields(source))
    if "finetuning" in source:
        source["finetuning"] = expand_finetuning(source["finetuning"])
    _validate_fields(source, SOURCE_FIELDS, "settings")
    if source.get("model", {}).get("type", "pi05") != "pi05":
        raise ValueError("The OpenPI G2 training entry point supports model.type: pi05")
    result = {}
    for public, native in V8_PATHS.items():
        value = _get(source, public)
        if value is not _MISSING:
            _put(result, native, value)
    return result


def experiment_to_native(source):
    """Partial experiment YAML: only the fields it overrides."""
    return to_native(source)


def complete_finetuning(settings):
    """Fill omitted LoRA options after inheritance, including inactive modules."""
    for module, spec in settings.get("finetuning", {}).items():
        if module in LORA_DEFAULTS:
            options = copy.deepcopy(LORA_DEFAULTS[module])
            options.update(spec.get("lora", {}))
            spec["lora"] = options
    return settings


def openpi_snapshot(settings):
    """Serialize complete native settings as a self-contained public snapshot."""
    result = {}
    for public, native in V8_PATHS.items():
        value = _get(settings, native)
        if value is not _MISSING:
            _put(result, public, value)
    result.setdefault("model", {})["type"] = "pi05"
    # Keep the resolved adapter choice in checkpoint metadata without exposing
    # it as a user-facing model option.
    if "input_layout" in settings.get("model", {}):
        result.setdefault("resolved", {})["input_layout"] = settings["model"]["input_layout"]
    order = (
        "experiment",
        "runtime",
        "model",
        "finetuning",
        "data",
        "training",
        "checkpoints",
        "normalization",
        "logging",
        "policy",
        "resolved",
    )
    return {key: result[key] for key in order if key in result}
