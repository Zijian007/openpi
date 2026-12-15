#!/usr/bin/env python3
"""Export a self-contained, training-free G2 OpenPI deployment bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import posixpath
import shlex
import shutil
import subprocess
import sys
from typing import Any

import yaml

from openpi.adapters.g2.bundle import (
    MANIFEST_FILENAME,
    NORM_STATS_FILENAME,
    TOKENIZER_RELPATH,
    export_deploy_bundle,
    resolve_checkpoint_for_export,
)

DEFAULT_REMOTE_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "deploy" / "remote.yaml"


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


def _load_remote_config(config_path: Path | None) -> dict[str, Any]:
    path = DEFAULT_REMOTE_CONFIG if config_path is None else config_path
    if not path.exists():
        if config_path is not None:
            raise FileNotFoundError(f"Remote config file not found: {config_path}")
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Remote config must be a YAML mapping: {path}")
    return loaded


def _resolve_remote_target(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.no_push:
        return None
    has_cli_override = any(
        value is not None
        for value in (args.remote_user, args.remote_host, args.remote_port, args.remote_path)
    )
    cfg = _load_remote_config(args.remote_config)
    should_push = bool(args.push or has_cli_override or cfg.get("auto_push", False))
    if not should_push:
        return None

    user = str(args.remote_user if args.remote_user is not None else cfg.get("user", "")).strip()
    host = str(args.remote_host if args.remote_host is not None else cfg.get("host", "")).strip()
    path = str(args.remote_path if args.remote_path is not None else cfg.get("path", "")).strip()
    raw_port = args.remote_port if args.remote_port is not None else cfg.get("port", 22)
    port = int(22 if raw_port is None else raw_port)

    missing = [name for name, val in (("user", user), ("host", host), ("path", path)) if not val]
    if missing:
        raise ValueError(
            f"Remote push requires {', '.join(missing)}. "
            f"Configure them in {DEFAULT_REMOTE_CONFIG} or pass --remote-user/--remote-host/--remote-path."
        )
    if port <= 0:
        raise ValueError(f"Invalid remote SSH port: {port}")
    return {"user": user, "host": host, "port": port, "path": path}


def _remote_bundle_name(output_dir: Path, source_checkpoint: Path, custom_output: Path | None) -> str:
    if custom_output is not None:
        return output_dir.name
    exp_name = source_checkpoint.parent.parent.name
    return f"{exp_name}_{output_dir.name}"


def _push_bundle(output_dir: Path, remote: dict[str, Any], bundle_name: str) -> str:
    base_path = remote["path"].rstrip("/") or "/"
    remote_dir = posixpath.join(base_path, bundle_name)
    ssh_target = f"{remote['user']}@{remote['host']}"
    port = str(remote["port"])

    subprocess.run(
        ["ssh", "-p", port, ssh_target, f"mkdir -p {shlex.quote(remote_dir)}"],
        check=True,
    )
    if shutil.which("rsync"):
        subprocess.run(
            [
                "rsync",
                "-avh",
                "--progress",
                "--delete",
                "-e",
                f"ssh -p {port}",
                f"{output_dir}/",
                f"{ssh_target}:{remote_dir}/",
            ],
            check=True,
        )
    else:
        subprocess.run(
            ["scp", "-r", "-P", port, f"{output_dir}/.", f"{ssh_target}:{remote_dir}/"],
            check=True,
        )
    return remote_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export a clean, self-contained G2 OpenPI deployment bundle from a training checkpoint "
            "(omits optimizer train_state and training-only settings)."
        )
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Path to a specific training checkpoint step directory (e.g. runs/<exp>/checkpoints/30000).",
    )
    source.add_argument(
        "--run",
        type=Path,
        help="Path to a training run directory (e.g. runs/<exp>); automatically exports the latest complete step.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Target bundle directory (default: runs/<exp>/exports/step_<step>).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory.",
    )
    parser.add_argument(
        "--no-tokenizer",
        action="store_true",
        help="Skip bundling paligemma_tokenizer.model (target host will use its local cache or GCS).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Explicit local paligemma_tokenizer.model file to bundle instead of default OpenPI cache.",
    )
    push_group = parser.add_mutually_exclusive_group()
    push_group.add_argument(
        "--push",
        action="store_true",
        help="Copy the exported bundle to a remote server after export (uses remote.yaml + --remote-* overrides).",
    )
    push_group.add_argument(
        "--no-push",
        action="store_true",
        help="Skip pushing to the remote server even if auto_push is enabled in remote.yaml.",
    )
    parser.add_argument(
        "--remote-config",
        type=Path,
        default=None,
        help=f"Path to remote deploy YAML config (default: {DEFAULT_REMOTE_CONFIG}).",
    )
    parser.add_argument("--remote-user", default=None, help="Remote SSH username (overrides remote.yaml).")
    parser.add_argument("--remote-host", default=None, help="Remote domain or IP (overrides remote.yaml).")
    parser.add_argument("--remote-port", type=int, default=None, help="Remote SSH port (default: 22).")
    parser.add_argument("--remote-path", default=None, help="Remote parent directory for exported bundles.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.no_tokenizer and args.tokenizer_path is not None:
        raise ValueError("--no-tokenizer cannot be combined with --tokenizer-path")

    remote = _resolve_remote_target(args)
    checkpoint = resolve_checkpoint_for_export(checkpoint=args.checkpoint, run=args.run)
    result = export_deploy_bundle(
        checkpoint,
        args.output,
        overwrite=args.overwrite,
        include_tokenizer=not args.no_tokenizer,
        tokenizer_source=args.tokenizer_path,
    )

    manifest = result.manifest
    contents = [MANIFEST_FILENAME, NORM_STATS_FILENAME, "params/"]
    if result.tokenizer_included:
        contents.append(TOKENIZER_RELPATH)

    print(f"Exported G2 deploy bundle: {result.output_dir}")
    print(f"  Source checkpoint : {result.source_checkpoint}")
    print(f"  Bundle format     : {manifest['format']}")
    print(f"  Arm / Cameras     : {manifest['arm']} / {', '.join(manifest['cameras'])}")
    print(f"  Contents          : {', '.join(contents)}")
    print(f"  Bundle size       : {_format_size(result.total_bytes)} (params: {_format_size(result.params_bytes)})")
    if result.skipped_train_state_bytes:
        print(f"  Skipped           : train_state/ ({_format_size(result.skipped_train_state_bytes)})")

    if remote is not None:
        bundle_name = _remote_bundle_name(result.output_dir, result.source_checkpoint, args.output)
        print()
        print(f"Pushing bundle to {remote['user']}@{remote['host']}:{remote['path']} ...")
        remote_dir = _push_bundle(result.output_dir, remote, bundle_name)
        print(f"Pushed to           : {remote['user']}@{remote['host']}:{remote_dir}")
        print()
        print("Deploy on the remote GPU host:")
        print(f"  bash scripts/g2/deploy/serve_policy.sh --policy.dir {remote_dir}")
    else:
        print()
        print("Deploy on any GPU host with shared OpenPI code:")
        print(f"  bash scripts/g2/deploy/serve_policy.sh --policy.dir {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
