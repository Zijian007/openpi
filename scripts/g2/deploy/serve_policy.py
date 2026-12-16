#!/usr/bin/env python3
"""G2-only deployment entrypoint; the native OpenPI server remains robot agnostic."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import os
from pathlib import Path
import time
from typing import Literal


@dataclasses.dataclass
class Checkpoint:
    dir: str


@dataclasses.dataclass
class Args:
    policy: Checkpoint = dataclasses.field(default_factory=lambda: Checkpoint(dir=""))
    default_prompt: str | None = None
    host: str = "0.0.0.0"
    port: int = 8001
    image_encoding: str = "jpeg"
    record: bool = False
    warmup: bool = True
    rtc: bool = True
    rtc_soft_overlap_steps: int | None = None
    rtc_prefix_attention_schedule: Literal["linear", "exp"] = "exp"
    rtc_max_guidance_weight: float = 10.0


def create_policy(args: Args):
    from openpi.adapters.g2 import policy as policy_adapter
    from openpi.models.rtc import RTCConfig

    if args.policy is None or not args.policy.dir:
        raise ValueError("G2 serving requires a checkpoint path (--policy.dir or deploy config)")
    return policy_adapter.create_trained_policy(
        args.policy.dir,
        default_prompt=args.default_prompt,
        rtc_config=RTCConfig(
            soft_overlap_steps=args.rtc_soft_overlap_steps,
            prefix_attention_schedule=args.rtc_prefix_attention_schedule,
            max_guidance_weight=args.rtc_max_guidance_weight,
        )
        if args.rtc
        else None,
    )


def _identity_pose20():
    import numpy as np

    pose = np.zeros(20, np.float32)
    pose[3:9] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    pose[13:19] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    return pose


def _warmup_observation(policy) -> dict:
    """Synthetic observation using only fields the checkpoint contract declares."""
    import numpy as np

    from openpi.adapters.g2.contract import CAMERA_OBSERVATION_KEYS
    from openpi.adapters.g2.server import connection_metadata

    wire = connection_metadata(policy.metadata)
    spec = wire["observation_spec"]
    image_sizes = wire.get("image_sizes") or {}
    obs = {}
    for camera in wire["required_cameras"]:
        h, w = image_sizes.get(camera, [224, 224])
        obs[CAMERA_OBSERVATION_KEYS[camera]] = np.zeros((int(h), int(w), 3), np.uint8)
    if spec["prompt"]:
        obs["prompt"] = "warmup"
    pose = _identity_pose20()
    joint = np.zeros(16, np.float32)
    if spec["joint"]:
        obs["observation/joint"] = joint.copy()
        obs["observation/state"] = joint.copy()
    if spec["pose"]:
        obs["observation/pose"] = pose.copy()
        obs.setdefault("observation/state", pose.copy())
    count = spec["history_steps"]
    for key in spec["context_keys"]:
        if key in ("command_pose", "previous_command_pose", "object_pose", "start_pose"):
            obs[f"observation/{key}"] = pose.copy()
        elif key in ("object_joint", "start_joint", "command_joint"):
            obs[f"observation/{key}"] = joint.copy()
        elif key == "base_to_parent":
            obs["observation/base_to_parent"] = np.eye(4, dtype=np.float32)
        elif key == "pose_history":
            obs["observation/pose_history"] = np.stack([pose] * count)
        elif key == "joint_history":
            obs["observation/joint_history"] = np.stack([joint] * count)
        elif key == "image_history":
            for camera in wire["required_cameras"]:
                h, w = image_sizes.get(camera, [224, 224])
                obs[CAMERA_OBSERVATION_KEYS[camera]] = np.zeros((count, int(h), int(w), 3), np.uint8)
    return obs


def _warmup(policy, args: Args) -> None:
    if not args.warmup:
        return
    obs = _warmup_observation(policy)
    previous_actions = None
    for step in range(4 if args.rtc else 2):
        if args.rtc and step == 2:
            obs.update(rtc_enabled=True, prev_chunk_left_over=previous_actions, inference_delay=2)
        start = time.monotonic()
        result = policy.infer(obs)
        previous_actions = result["actions"]
        logging.info(
            "G2 warmup step=%d infer_ms=%.1f actions=%s",
            step,
            (time.monotonic() - start) * 1000,
            previous_actions.shape,
        )

    policy.reset()


def main(args: Args) -> None:
    from openpi.adapters.g2 import policy as policy_adapter
    from openpi.adapters.g2.server import G2PolicyServer

    policy = create_policy(args)
    metadata = policy.metadata
    _warmup(policy, args)
    if args.record:
        policy = policy_adapter.G2PolicyRecorder(policy, "policy_records")
    G2PolicyServer(
        policy=policy, host=args.host, port=args.port, metadata=metadata, image_encoding=args.image_encoding
    ).serve_forever()


def validate_args(args: Args) -> Args:
    if not isinstance(args.policy.dir, str) or not args.policy.dir.strip():
        raise ValueError("policy.dir must be a nonempty path")
    if not isinstance(args.host, str) or not args.host.strip():
        raise ValueError("host must be a nonempty string")
    if type(args.port) is not int or not 0 < args.port < 65536:
        raise ValueError("port must be an integer in [1, 65535]")
    if args.image_encoding not in ("jpeg", "raw"):
        raise ValueError("image_encoding must be jpeg or raw")
    for field in ("warmup", "record", "rtc"):
        if type(getattr(args, field)) is not bool:
            raise ValueError(f"{field} must be boolean")
    if args.rtc_soft_overlap_steps is not None and (
        type(args.rtc_soft_overlap_steps) is not int or args.rtc_soft_overlap_steps < 0
    ):
        raise ValueError("rtc_soft_overlap_steps must be null or a non-negative integer")
    if args.rtc_prefix_attention_schedule not in ("linear", "exp"):
        raise ValueError("rtc_prefix_attention_schedule must be 'linear' or 'exp'")
    max_guidance = args.rtc_max_guidance_weight
    if (
        isinstance(max_guidance, bool)
        or not isinstance(max_guidance, (int, float))
        or not math.isfinite(max_guidance)
        or max_guidance <= 0
    ):
        raise ValueError("rtc_max_guidance_weight must be a finite positive number")
    return dataclasses.replace(args, rtc_max_guidance_weight=float(max_guidance))


def load_deploy_config(path: Path, *, apply_runtime: bool = False) -> Args:
    """Deployment owns process settings; model semantics come from checkpoint assets."""
    from openpi.adapters.g2.config import read_yaml

    raw = read_yaml(path)
    allowed = {"checkpoint", "server", "runtime"}
    if set(raw) != allowed:
        raise ValueError(f"deployment config fields must be {sorted(allowed)}")
    server, runtime = raw["server"], raw["runtime"]
    server_keys = {"host", "port", "image_encoding", "warmup", "record", "rtc"}
    if not isinstance(server, dict) or set(server) != server_keys:
        raise ValueError(f"server config fields must be {sorted(server_keys)}")
    rtc = server["rtc"]
    rtc_keys = {"enabled", "soft_overlap_steps", "prefix_attention_schedule", "max_guidance_weight"}
    if not isinstance(rtc, dict) or set(rtc) != rtc_keys:
        raise ValueError(f"server.rtc config fields must be {sorted(rtc_keys)}")
    gpus = runtime.get("gpus") if isinstance(runtime, dict) else None
    if (
        not isinstance(runtime, dict)
        or set(runtime) != {"gpus"}
        or not isinstance(gpus, list)
        or not gpus
        or any(type(gpu) is not int or gpu < 0 for gpu in gpus)
        or len(set(gpus)) != len(gpus)
    ):
        raise ValueError("runtime.gpus must be a nonempty list of unique nonnegative GPU IDs")
    args = validate_args(
        Args(
            policy=Checkpoint(dir=raw["checkpoint"]),
            host=server["host"],
            port=server["port"],
            image_encoding=server["image_encoding"],
            warmup=server["warmup"],
            record=server["record"],
            rtc=rtc["enabled"],
            rtc_soft_overlap_steps=rtc["soft_overlap_steps"],
            rtc_prefix_attention_schedule=rtc["prefix_attention_schedule"],
            rtc_max_guidance_weight=rtc["max_guidance_weight"],
        )
    )
    if apply_runtime:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, gpus)))
    return args


def cli(argv: list[str] | None = None) -> None:
    import tyro

    from openpi.adapters.g2.config import DEFAULT_DEPLOY_CONFIG

    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", "--deploy-config", dest="deploy_config", type=Path, default=DEFAULT_DEPLOY_CONFIG)
    known, remaining = parser.parse_known_args(argv)
    defaults = load_deploy_config(known.deploy_config, apply_runtime=True)
    merged = validate_args(
        tyro.cli(
            Args,
            args=remaining,
            default=defaults,
            description="G2 policy server. Select deployment YAML with --config PATH (alias: --deploy-config).",
        )
    )
    main(merged)


if __name__ == "__main__":
    cli()
