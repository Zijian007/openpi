#!/usr/bin/env python3
"""Export a self-contained, training-free G2 OpenPI deployment bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from openpi.adapters.g2.bundle import (
    MANIFEST_FILENAME,
    NORM_STATS_FILENAME,
    TOKENIZER_RELPATH,
    export_deploy_bundle,
    resolve_checkpoint_for_export,
)


def _format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.2f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{num_bytes} B"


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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.no_tokenizer and args.tokenizer_path is not None:
        raise ValueError("--no-tokenizer cannot be combined with --tokenizer-path")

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
    print()
    print("Deploy on any GPU host with shared OpenPI code:")
    print(f"  bash scripts/g2/deploy/serve_policy.sh --policy.dir {result.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
