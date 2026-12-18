#!/usr/bin/env python3
"""Run G2 normalization and training from one YAML experiment configuration."""

from __future__ import annotations

import argparse
import codecs
from contextlib import ExitStack
import datetime as dt
import errno
import json
import os
from pathlib import Path
import pty
import re
import signal
from string import Formatter
import subprocess
import sys
import tempfile
import termios
from zoneinfo import ZoneInfo

import yaml

from openpi.adapters.g2 import config as g2_config
from openpi.adapters.g2.training_config import to_native
from openpi.adapters.g2.wandb_logging import install as install_g2_wandb
from openpi.shared.wandb_preflight import check_wandb

PROJECT_ROOT = g2_config.PROJECT_ROOT


def resolve_under_project(path: str, project_root: Path = PROJECT_ROOT) -> Path:
    return (project_root / Path(path).expanduser()).resolve()


def _space_name(policy: dict, group: str) -> str:
    parts = []
    for branch in ("pose", "joint"):
        spec = policy[group][branch]
        if not spec["enabled"]:
            continue
        delta = spec["delta"]
        representation = ("dse3" if delta["mode"] == "se3" else "dcomp") if delta["enabled"] else "abs"
        label = branch
        if group == "state" and branch == "pose":
            comps = spec["components"]
            if comps["position"] and not comps["rotation"]:
                label = "pos"
            elif comps["rotation"] and not comps["position"]:
                label = "rot"
        parts.append(f"{group[0]}{label}_{representation}")
    if group == "state" and not parts:
        return "sgripper" if policy["state"]["gripper"]["enabled"] else "snone"
    return "_".join(parts)


def _slug(text: str) -> str:
    return re.sub(r"[^\w-]+", "_", text).strip("_")


def _format_steps(steps: int | None) -> str:
    if steps is None:
        return ""
    if steps >= 1000 and steps % 1000 == 0:
        return f"{steps // 1000}k"
    return str(steps)


def _dataset_name(data: dict, layers: dict[str, str | None] | None) -> str:
    preset_path = (layers or {}).get("dataset_preset")
    if preset_path:
        return _slug(Path(preset_path).stem)
    if "sources" in data:
        return f"mix{len(data['sources'])}"
    raw_path = data.get("path", "")
    path = Path(raw_path)
    label = path.parent.name if path.name.lower().startswith("lerobot_v") and path.parent.name else path.name
    return _slug(label) or "dataset"


def _finetuning_name(settings: dict, layers: dict[str, str | None] | None) -> str:
    modes = g2_config.finetuning_modes(settings)
    preset_path = (layers or {}).get("finetuning_preset")
    if preset_path:
        preset_file = Path(preset_path)
        if preset_file.is_file():
            preset_raw = g2_config.read_yaml(preset_file)
            preset_modes = {
                module: preset_raw[module]["mode"]
                for module in ("vision", "language", "action_expert")
                if isinstance(preset_raw.get(module), dict) and "mode" in preset_raw[module]
            }
            if preset_modes == modes:
                return _slug(preset_file.stem)
    return f"v{modes['vision']}_l{modes['language']}_a{modes['action_expert']}"


def _resolve_experiment_name(
    settings: dict,
    config_path: Path,
    layers: dict[str, str | None] | None = None,
) -> str:
    template = settings["experiment"]["name"]
    is_auto = template == "auto"
    if not is_auto and "{" not in template and "}" not in template:
        return template
    if settings["checkpoints"]["resume"]:
        raise ValueError(
            "Resume requires an explicit experiment directory; use --resume-from <run_dir> (or pass --exp-name)"
        )
    policy = settings["policy"]
    state_name = _space_name(policy, "state")
    action_name = _space_name(policy, "action")
    history = str(policy["timing"]["history_steps"])
    policy_preset_path = (layers or {}).get("policy_preset")
    policy_name = (
        _slug(Path(policy_preset_path).stem) if policy_preset_path else f"{state_name}_{action_name}_h{history}"
    )
    train = settings["training"]
    values = {
        "date": dt.datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%d"),
        "task": _slug(config_path.stem),
        "dataset": _dataset_name(settings["data"], layers),
        "arm": settings["experiment"]["arm"],
        "model": "pi05",
        "finetuning": _finetuning_name(settings, layers),
        "policy": policy_name,
        "state": state_name,
        "action": action_name,
        "history": history,
        "batch": str(train["batch_size"]),
        "steps": _format_steps(train["num_train_steps"]),
        "lr": f"{train['peak_lr']:g}",
        "version": "v01",
    }
    if is_auto:
        parts = [
            "{date}",
            "{dataset}",
            "{arm}",
            "{model}",
            *(["{finetuning}"] if values["finetuning"] else []),
            "{policy}",
            *(["bs{batch}"] if values["batch"] else []),
            *(["{steps}"] if values["steps"] else []),
            "{version}",
        ]
        template = "_".join(parts)
    try:
        tokens = list(Formatter().parse(template))
        for _, field, format_spec, conversion in tokens:
            if field is not None and (field not in values or format_spec or conversion):
                raise ValueError(f"Unsupported experiment.name placeholder: {field!r}")
    except ValueError as error:
        raise ValueError(f"Invalid experiment.name template: {error}") from error
    if any(field == "version" for _, field, _, _ in tokens):
        # Match only runs from this template and start date.
        pattern = "".join(
            re.escape(literal)
            + (r"v(\d+)" if field == "version" else re.escape(values[field]) if field is not None else "")
            for literal, field, _, _ in tokens
        )
        root = Path(settings["checkpoints"]["base_dir"])
        versions = []
        if root.is_dir():
            for entry in root.iterdir():
                match = re.fullmatch(pattern, entry.name)
                if match:
                    versions.append(int(match[1]))
        values["version"] = f"v{max(versions, default=0) + 1:02d}"
    name = template.format_map(values)
    if not name or name in (".", "..") or "/" in name or "\\" in name or "{" in name or "}" in name:
        raise ValueError("Generated experiment.name must be a nonempty directory name without braces")
    return name


def _resolve_init_params_path(raw: str) -> str:
    """Resolve --init-from / model.pretrained_path from a run dir, checkpoint step dir, or params dir."""
    if "://" in raw:
        return raw
    candidate = resolve_under_project(raw)
    if (candidate / "checkpoints").is_dir():
        from openpi.adapters.g2.resume import latest_checkpoint

        return str(latest_checkpoint(candidate / "checkpoints") / "params")
    if (candidate / "params").is_dir():
        return str(candidate / "params")
    return str(candidate)


def _parse_argv(argv: list[str]):
    if "--" in argv:
        split_at = argv.index("--")
        argv, extra_args = argv[:split_at], tuple(argv[split_at + 1 :])
    else:
        extra_args = ()
    parser = argparse.ArgumentParser(
        description=__doc__,
        argument_default=argparse.SUPPRESS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    mode_group = parser.add_argument_group("training mode")
    mode_group.add_argument(
        "--config",
        type=Path,
        help="training YAML file (default: scripts/g2/configs/train/default.yaml; relative to repo root)",
    )
    mode_group.add_argument(
        "--resume-from",
        type=Path,
        metavar="RUN_DIR",
        help="resume an existing run from its latest complete checkpoint (uses saved config & norm stats)",
    )
    mode_group.add_argument(
        "--init-from",
        dest="params_path",
        metavar="PATH",
        help="start a new run initialized from weights (accepts <run_dir>, <ckpt_step_dir>, <params_dir>, or gs://...)",
    )
    mode_group.add_argument("--dry-run", action="store_true", help="print resolved config without reading data or training")
    mode_group.add_argument("--norm-only", action="store_true", help="compute normalization stats only and exit")
    mode_group.add_argument(
        "--smoke",
        action=argparse.BooleanOptionalAction,
        help="20-step batch=1 smoke run; preserves module finetuning modes",
    )

    exp_group = parser.add_argument_group("experiment & paths")
    exp_group.add_argument("--exp-name", help="override experiment.name (concrete name or template)")
    exp_group.add_argument("--arm", choices=("both", "left", "right"), help="active arm selection")
    exp_group.add_argument("--local-config", type=Path, help="machine-local environment YAML (default: configs/local.yaml)")
    exp_group.add_argument("--no-local", action="store_true", help="ignore scripts/g2/configs/local.yaml")
    exp_group.add_argument("--data-path", help="single-source dataset path override")
    exp_group.add_argument("--data-root", help="dataset root directory override")
    exp_group.add_argument("--checkpoint-base-dir", help="runs/checkpoints root directory override")
    exp_group.add_argument("--assets-base-dir", help="shared norm stats cache directory override")
    exp_group.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        help="overwrite an existing experiment directory (ignored when resuming)",
    )

    ft_group = parser.add_argument_group("finetuning")
    for module in ("vision", "language", "action-expert"):
        ft_group.add_argument(
            f"--{module}-mode",
            choices=("frozen", "lora", "full"),
            help=f"override {module.replace('-', '_')} training mode",
        )

    hp_group = parser.add_argument_group("hyperparameters")
    hp_group.add_argument("--batch-size", type=int, help="global batch size")
    hp_group.add_argument("--steps", dest="num_train_steps", type=int, help="target total training steps")
    hp_group.add_argument("--peak-lr", type=float, help="cosine schedule peak learning rate")
    hp_group.add_argument("--decay-lr", type=float, help="cosine schedule final learning rate")
    hp_group.add_argument("--warmup-steps", type=int, help="linear warmup steps")
    hp_group.add_argument("--decay-steps", type=int, help="cosine decay horizon steps")
    hp_group.add_argument("--action-horizon", type=int, help="action chunk horizon H")
    hp_group.add_argument("--seed", type=int, help="random seed")
    hp_group.add_argument("--num-workers", type=int, help="DataLoader worker processes")
    hp_group.add_argument("--fsdp-devices", type=int, help="number of FSDP devices per shard group")

    ckpt_group = parser.add_argument_group("checkpoints & logging")
    ckpt_group.add_argument("--save-interval", type=int, help="save checkpoint every N steps")
    ckpt_group.add_argument(
        "--keep-period",
        type=lambda value: None if value.lower() in ("none", "null") else int(value),
        help="permanently keep checkpoints divisible by N (or none/null)",
    )
    ckpt_group.add_argument("--log-interval", type=int, help="log training metrics every N steps")
    ckpt_group.add_argument("--wandb", nargs="?", const="on", choices=("auto", "on", "off"), help="W&B logging mode")
    ckpt_group.add_argument("--no-wandb", dest="wandb", action="store_const", const="off", help="shortcut for --wandb off")
    ckpt_group.add_argument("--wandb-project", help="W&B project name")

    norm_group = parser.add_argument_group("normalization")
    norm_group.add_argument("--norm", choices=("auto", "force", "skip"), help="norm stats mode")
    norm_group.add_argument("--force-norm", dest="norm", action="store_const", const="force", help="shortcut for --norm force")
    norm_group.add_argument("--skip-norm", dest="norm", action="store_const", const="skip", help="shortcut for --norm skip")
    norm_group.add_argument("--max-frames", type=int, help="subsample at most N frames when estimating norm stats")

    parser.add_argument("--stage", choices=("norm", "train"), help=argparse.SUPPRESS)
    parser.add_argument("--resolved-config", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args(argv), extra_args


def _resolve_with_layers(args):
    overrides = vars(args).copy()
    layers: dict[str, str | None] = {}
    if hasattr(args, "resume_from"):
        from openpi.adapters.g2.resume import latest_checkpoint

        if hasattr(args, "config"):
            raise ValueError(
                "--resume-from uses the checkpoint's saved config and cannot be combined with --config; "
                "to train a new config from old weights, use --config <YAML> --init-from <run_or_ckpt>"
            )
        if hasattr(args, "params_path"):
            raise ValueError(
                "--resume-from cannot be combined with --init-from; "
                "use --resume-from <run_dir> to continue the same run, "
                "or --config <YAML> --init-from <run_or_ckpt> to start a new run from its weights"
            )
        run = resolve_under_project(str(args.resume_from))
        snapshot = latest_checkpoint(run / "checkpoints") / "assets" / g2_config.CHECKPOINT_CONFIG
        settings = g2_config.normalize_settings(g2_config.read_yaml(snapshot)["settings"])
        overrides.update(resume=True, exp_name=run.name, checkpoint_base_dir=str(run.parent))
        args.config = snapshot
        layers = {"checkpoint_snapshot": str(snapshot)}
    else:
        config_path = getattr(args, "config", g2_config.DEFAULT_CONFIG)
        args.config = config_path
        if getattr(args, "no_local", False) and hasattr(args, "local_config"):
            raise ValueError("Cannot combine --no-local with --local-config")
        if getattr(args, "no_local", False):
            settings, layers = g2_config.load_settings_with_layers(config_path, local_config=None)
        elif hasattr(args, "local_config"):
            settings, layers = g2_config.load_settings_with_layers(
                config_path, local_config=resolve_under_project(str(args.local_config))
            )
        else:
            settings, layers = g2_config.load_settings_with_layers(config_path)
    settings["runtime"]["mem_fraction"] = float(
        os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", settings["runtime"]["mem_fraction"])
    )
    settings = g2_config.resolve_settings(settings, overrides)
    if not settings["experiment"]["name"]:
        if settings["checkpoints"]["resume"]:
            raise ValueError("Resume requires an explicit experiment directory; use --resume-from <run_dir>")
        prefix = "g2_vr_smoke" if settings["run"]["smoke"] else "g2_vr_pi05"
        stamp = dt.datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%d_%H%M%S_%f")
        settings["experiment"]["name"] = f"{prefix}_{stamp}"
    for section, key in (("data", "root"), ("checkpoints", "base_dir"), ("checkpoints", "assets_dir")):
        settings[section][key] = str(resolve_under_project(settings[section][key]))
    settings["model"]["params_path"] = _resolve_init_params_path(settings["model"]["params_path"])
    settings["experiment"]["name"] = _resolve_experiment_name(settings, args.config, layers=layers)
    return settings, layers


def _resolve(args):
    settings, _ = _resolve_with_layers(args)
    return settings


def _setup_runtime(settings):
    os.environ["HF_LEROBOT_HOME"] = settings["data"]["root"]
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, settings["runtime"]["gpus"])))
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = str(settings["runtime"]["mem_fraction"])


def _check_dataset(settings):
    from g2_policy_protocol.processing.dataset_sources import resolve_sources

    for source in resolve_sources(settings["data"], base_dir=PROJECT_ROOT):
        try:
            _check_source(Path(source["path"]), settings)
        except (OSError, ValueError) as error:
            raise type(error)(f"Source {source['name']}: {error}") from error


def _check_source(root, settings):
    for name in ("info.json", "episodes_stats.jsonl"):
        if not (root / "meta" / name).is_file():
            raise FileNotFoundError(f"LeRobot v2.1 dataset file missing: {root / 'meta' / name}")
    info = json.loads((root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v2.1":
        raise ValueError(f"Expected LeRobot v2.1 in {root}, got {info.get('codebase_version')!r}")
    from g2_policy_protocol.contracts.dataset import validate_dataset_contract

    validate_dataset_contract(
        info.get("features", {}),
        info,
        settings["policy"],
        tuple(f"observation.images.{camera}" for camera in g2_config.selected_cameras(settings)),
    )


def _run_stage(stage: str, snapshot: Path):
    payload = g2_config.read_yaml(snapshot)
    settings = to_native(payload["settings"])
    _setup_runtime(settings)  # must precede importing JAX/LeRobot
    config = g2_config.build_train_config(
        settings,
        tuple(payload["extra_args"]),
        resume_checkpoint=Path(payload["resume_checkpoint"]) if payload.get("resume_checkpoint") else None,
        resume_training=payload.get("training_state_config"),
        saved_asset_id=payload.get("asset_id"),
    )
    # scripts/ contains the official entrypoints, without needing to be a package.
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    if stage == "norm":
        from compute_norm_stats import compute_norm_stats

        compute_norm_stats(config, max_frames=settings["normalization"]["max_frames"])
        signature = config.assets_dirs / g2_config.asset_id(settings) / "g2_norm_config.yaml"
        signature.write_text(yaml.safe_dump(g2_config.normalization_signature(settings), sort_keys=False))
    else:
        from train import main as train_main

        install_g2_wandb(config)
        try:
            train_main(config)
        finally:
            # Only publish the authoritative record after native initialization/restoration wrote it.
            record = config.checkpoint_dir / g2_config.CHECKPOINT_CONFIG
            if record.is_file():
                (g2_config.run_dir(settings) / g2_config.CHECKPOINT_CONFIG).write_text(record.read_text())


def normalize_child_status(return_code: int) -> int:
    """Map a negative wait status (-signal) to the conventional 128+signal exit code."""
    if return_code < 0:
        return 128 + (-return_code)
    return return_code


def _print_interrupt_hint(run_dir: Path | None) -> None:
    if run_dir is None:
        print("\nChild process interrupted.", file=sys.stderr)
        return
    from openpi.adapters.g2.resume import latest_checkpoint

    try:
        checkpoint = latest_checkpoint(run_dir / "checkpoints")
    except FileNotFoundError:
        print("\nTraining interrupted before a complete checkpoint was saved.", file=sys.stderr)
        return
    print(
        f"\nTraining interrupted (latest complete checkpoint: step {checkpoint.name}).\n"
        f"Resume with:\n"
        f"  bash scripts/g2/train/train_pipeline.sh --resume-from {run_dir}",
        file=sys.stderr,
    )


def _run_command(command: list[str], *, log_path: Path | None = None, on_interrupt_run_dir: Path | None = None) -> None:
    # Ignore SIGINT/SIGTERM here so Ctrl+C reaches train.py, which saves the current
    # step. This process keeps waiting until that checkpoint write finishes.
    use_pty = log_path is not None and sys.stdout.isatty()
    with ExitStack() as resources:
        log = resources.enter_context(log_path.open("ab")) if log_path else None
        master_fd = slave_fd = None
        if use_pty:
            master_fd, slave_fd = pty.openpty()
            resources.callback(os.close, master_fd)

            def resize_terminal(*_):
                try:
                    size = os.get_terminal_size(sys.stdout.fileno())
                    termios.tcsetwinsize(master_fd, (size.lines, size.columns))
                except OSError:
                    pass

            resize_terminal()
        try:
            process = subprocess.Popen(
                [sys.executable, *command],
                cwd=PROJECT_ROOT,
                stdout=slave_fd if use_pty else subprocess.PIPE if log else None,
                stderr=subprocess.STDOUT if log else None,
            )
        finally:
            if slave_fd is not None:
                os.close(slave_fd)
        if process.stdout is not None:
            resources.enter_context(process.stdout)
        previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if use_pty:
            previous[signal.SIGWINCH] = signal.getsignal(signal.SIGWINCH)
            signal.signal(signal.SIGWINCH, resize_terminal)
        try:
            if log:
                output_fd = master_fd if use_pty else process.stdout.fileno()
                binary_console = getattr(sys.stdout, "buffer", None)
                decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
                while True:
                    try:
                        chunk = os.read(output_fd, 8192)
                    except OSError as error:
                        if use_pty and error.errno == errno.EIO:
                            break
                        raise
                    if not chunk:
                        break
                    log.write(chunk)
                    log.flush()
                    if binary_console is not None:
                        binary_console.write(chunk)
                        binary_console.flush()
                    else:
                        sys.stdout.write(decoder.decode(chunk))
                        sys.stdout.flush()
                if binary_console is None:
                    sys.stdout.write(decoder.decode(b"", final=True))
                    sys.stdout.flush()
            return_code = process.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    return_code = normalize_child_status(return_code)
    if return_code in (128 + signal.SIGINT, 128 + signal.SIGTERM):
        _print_interrupt_hint(on_interrupt_run_dir)
        raise SystemExit(return_code)
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, [sys.executable, *command])


def main(argv: list[str] | None = None) -> None:
    args, extra_args = _parse_argv(list(argv if argv is not None else sys.argv[1:]))
    if hasattr(args, "stage"):
        _run_stage(args.stage, args.resolved_config)
        return
    settings, layers = _resolve_with_layers(args)
    g2_config.validate_extra_args(extra_args)
    _setup_runtime(settings)
    if "sources" in settings["data"]:
        from openpi.adapters.g2.mixture import prepare_mixture

        sources = prepare_mixture(settings, base_dir=PROJECT_ROOT)
        mixture = settings["mixture"]
        for source, ratio, lengths, repeats in zip(
            sources, mixture["proportions"], mixture["lengths"], mixture["plan"], strict=True
        ):
            samples = sum(lengths)
            virtual_samples = sum(length * count for length, count in zip(lengths, repeats, strict=True))
            print(
                f"Source {source['name']}: {source['path']} (actual share {ratio:.2%}) | "
                f"episodes: {len(lengths)} | samples: {samples} | virtual samples: {virtual_samples} | "
                f"episode copies: {min(repeats)}-{max(repeats)}"
            )
    name = g2_config.training_config_name(settings)
    norm_path = g2_config.normalization_cache_dir(settings) / g2_config.asset_id(settings) / "norm_stats.json"
    run_dir = g2_config.run_dir(settings)
    ckpt_dir = g2_config.checkpoint_dir(settings)
    norm_only = getattr(args, "norm_only", False)
    dry_run = getattr(args, "dry_run", False)
    resume_checkpoint = None
    resume_training = None
    if settings["checkpoints"]["resume"]:
        if norm_only:
            raise ValueError(
                "--resume-from cannot be combined with --norm-only; pass a training YAML with --config to compute new stats"
            )
        from openpi.adapters.g2.resume import resolve_resume

        settings, extra_args, resume_checkpoint, resume_training = resolve_resume(settings, extra_args, ckpt_dir)
        saved_asset = (
            g2_config.read_yaml(resume_checkpoint / "assets" / g2_config.CHECKPOINT_CONFIG).get("asset_id")
            or g2_config.asset_id(settings)
        )
        norm_path = resume_checkpoint / "assets" / saved_asset / "norm_stats.json"
        skip_norm = True
    else:
        mode = settings["normalization"]["mode"]
        signature_path = norm_path.with_name("g2_norm_config.yaml")
        skip_norm = mode == "skip" or (
            mode == "auto"
            and norm_path.is_file()
            and signature_path.is_file()
            and g2_config.read_yaml(signature_path) == g2_config.normalization_signature(settings)
        )
    payload = {"settings": g2_config.public_settings(settings), "extra_args": list(extra_args)}
    if resume_checkpoint is not None:
        payload.update(
            resume_checkpoint=str(resume_checkpoint),
            training_state_config=resume_training,
            asset_id=saved_asset,
        )
        print(f"Resume checkpoint: {resume_checkpoint} (step={resume_checkpoint.name})")
        print(
            f"Target total steps: {settings['training']['num_train_steps']}; decay_steps: {settings['training']['decay_steps']}"
        )
        print("Normalization: checkpoint assets (normalization.mode only applies to new training)")
    print(f"YAML: {args.config.resolve()}\nTrainConfig: {name}\nRun: {run_dir}\nCheckpoint: {ckpt_dir}")
    active_layers = [(key, value) for key, value in layers.items() if value]
    if active_layers:
        print("Config layers:")
        for key, value in active_layers:
            print(f"  {key}: {value}")
    print(f"Norm stats: {norm_path} (skip={skip_norm})")
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    gpu_count = len([gpu for gpu in visible.split(",") if gpu.strip() and gpu.strip() != "-1"])
    batch = settings["training"]["batch_size"]
    fsdp = settings["training"]["fsdp_devices"]
    per_gpu = str(batch // gpu_count) if gpu_count and batch % gpu_count == 0 else "invalid division"
    groups = str(gpu_count // fsdp) if gpu_count and gpu_count % fsdp == 0 else "invalid division"
    print(
        f"GPU selection: {visible} | FSDP devices/group: {fsdp} | data-parallel groups: {groups} | "
        f"global batch: {batch} | batch/GPU: {per_gpu} (actual devices validated by JAX at training startup)"
    )
    print("Resolved experiment configuration:")
    # Only shorten the console view; workers and checkpoints retain the full snapshot.
    console_settings = dict(payload["settings"])
    if "mixture" in console_settings.get("resolved", {}):
        console_settings["resolved"] = dict(console_settings["resolved"])
        console_settings["resolved"]["mixture"] = {
            key: value
            for key, value in console_settings["resolved"]["mixture"].items()
            if key not in ("lengths", "plan")
        }
        print("Per-episode lengths and repeat plan omitted here; full details are saved in checkpoint assets.")
    print(yaml.safe_dump(console_settings, sort_keys=False, allow_unicode=True), flush=True)
    print("Derived policy contract:")
    print(yaml.safe_dump(g2_config.describe_policy(settings), sort_keys=False, allow_unicode=True), flush=True)
    if dry_run:
        if "sources" in settings["data"]:
            print("[dry-run] Read mixture metadata only; no video decoding, downloads, normalization, or training.")
        else:
            print("[dry-run] No data access, downloads, normalization, or training.")
        print(f"[1/2] {'reuse' if skip_norm else 'compute'} norm stats using the resolved config above")
        if not norm_only:
            print("[2/2] train using the same resolved config")
        return
    _check_dataset(settings)
    if (
        not norm_only
        and run_dir.exists()
        and not (settings["checkpoints"]["resume"] or settings["checkpoints"]["overwrite"])
    ):
        raise FileExistsError(
            f"Experiment exists: {run_dir}; choose a new experiment.name or use --resume-from {run_dir}"
        )
    if skip_norm and not norm_only and not norm_path.is_file():
        raise FileNotFoundError(f"Cannot skip normalization: {norm_path} does not exist")
    snapshot_text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
    if not norm_only:
        check_wandb(
            enabled=settings["wandb"]["mode"] == "on"
            or (settings["wandb"]["mode"] == "auto" and not settings["run"]["smoke"]),
        )
        run_dir.mkdir(parents=True, exist_ok=settings["checkpoints"]["resume"] or settings["checkpoints"]["overwrite"])
        # Record the attempt immediately; workers and each checkpoint retain their own snapshot.
        record = run_dir / g2_config.CHECKPOINT_CONFIG
        if record.exists() and not (run_dir / f"initial_{g2_config.CHECKPOINT_CONFIG}").exists():
            (run_dir / f"initial_{g2_config.CHECKPOINT_CONFIG}").write_text(record.read_text())
        record.write_text(snapshot_text)
        with (run_dir / "train.log").open("a") as log:
            log.write(f"\nYAML: {args.config.resolve()}\nRun: {run_dir}\nCheckpoint: {ckpt_dir}\n")
            log.write(snapshot_text)
    with tempfile.TemporaryDirectory(prefix="g2-train-", dir="/tmp") as temporary:
        snapshot = Path(temporary) / g2_config.CHECKPOINT_CONFIG
        snapshot.write_text(snapshot_text)
        worker = [str(Path(__file__).resolve()), "--resolved-config", str(snapshot)]
        if not skip_norm:
            print("[1/2] Computing norm stats", flush=True)
            _run_command([*worker, "--stage", "norm"], log_path=None if norm_only else run_dir / "train.log")
        else:
            print(f"[1/2] Reusing {norm_path}", flush=True)
        if not norm_only:
            print("[2/2] Training", flush=True)
            _run_command(
                [*worker, "--stage", "train"],
                log_path=run_dir / "train.log",
                on_interrupt_run_dir=run_dir,
            )
    print(f"Done: {norm_path if norm_only else ckpt_dir}")


if __name__ == "__main__":
    main()
