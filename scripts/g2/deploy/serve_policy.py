#!/usr/bin/env python3
"""G2-only deployment entrypoint; the native OpenPI server remains robot agnostic."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
from pathlib import Path
import time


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
    rtc_soft_overlap_steps: int = 5
    rtc_guidance: float = 10.0


def create_policy(args: Args):
    from openpi.adapters.g2 import policy as policy_adapter
    from openpi.models.rtc import RTCConfig

    if args.policy is None or not args.policy.dir:
        raise ValueError("G2 serving requires a checkpoint path (--policy.dir or deploy config)")
    return policy_adapter.create_trained_policy(
        args.policy.dir,
        default_prompt=args.default_prompt,
        rtc_config=RTCConfig(soft_overlap_steps=args.rtc_soft_overlap_steps, max_guidance_weight=args.rtc_guidance)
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


def load_deploy_config(path: Path, *, apply_runtime: bool = False) -> Args:
    """Deployment owns process settings; model semantics come from checkpoint assets."""
    from openpi.adapters.g2.config import read_yaml

    raw = read_yaml(path)
    allowed = {"checkpoint", "server", "runtime"}
    if set(raw) != allowed:
        raise ValueError(f"deployment config fields must be {sorted(allowed)}")
    server, runtime = raw["server"], raw["runtime"]
    server_keys = {"host", "port", "image_encoding", "warmup", "record", "rtc", "rtc_soft_overlap_steps", "rtc_guidance"}
    if not isinstance(server, dict) or set(server) != server_keys:
        raise ValueError(f"server config fields must be {sorted(server_keys)}")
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
    checkpoint = raw["checkpoint"]
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ValueError("checkpoint must be a nonempty path")
    if type(server["port"]) is not int or not 0 < server["port"] < 65536:
        raise ValueError("port must be an integer in [1, 65535]")
    if server["image_encoding"] not in ("jpeg", "raw"):
        raise ValueError("image_encoding must be jpeg or raw")
    for field in ("warmup", "record", "rtc"):
        if type(server[field]) is not bool:
            raise ValueError(f"{field} must be boolean")
    if apply_runtime:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", ",".join(map(str, gpus)))
    return Args(policy=Checkpoint(dir=checkpoint), **server)


def cli(argv: list[str] | None = None) -> None:
    import tyro

    from openpi.adapters.g2.config import DEFAULT_DEPLOY_CONFIG

    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", "--deploy-config", dest="deploy_config", type=Path, default=DEFAULT_DEPLOY_CONFIG)
    known, remaining = parser.parse_known_args(argv)
    defaults = load_deploy_config(known.deploy_config, apply_runtime=True)
    main(
        tyro.cli(
            Args,
            args=remaining,
            default=defaults,
            description="G2 policy server. Select deployment YAML with --config PATH (alias: --deploy-config).",
        )
    )


if __name__ == "__main__":
    cli()
