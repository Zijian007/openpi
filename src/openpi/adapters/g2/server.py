"""G2 protocol boundary; model-facing OpenPI observations remain unchanged."""

from collections.abc import Mapping
import logging
import time
from typing import Any

from g2_policy_protocol import protocol
from g2_policy_protocol.capabilities import policy_capabilities
from g2_policy_protocol.runtime.images import decode_images
from g2_policy_protocol.runtime.images import encode_jpeg
from g2_policy_protocol.runtime.server import PolicyServer
from g2_policy_protocol.types import InferenceResult
from g2_policy_protocol.types import Metadata
from g2_policy_protocol.types import MetadataOptions
from g2_policy_protocol.types import Observation
import numpy as np

from openpi.adapters.g2.contract import CAMERA_OBSERVATION_KEYS

logger = logging.getLogger(__name__)


def _warmup_jpeg_transport(metadata: Metadata) -> None:
    """Pay JPEG codec initialization before the robot's first observation arrives."""
    if metadata["image_encoding"] != "jpeg" or not metadata["required_cameras"]:
        return
    start = time.monotonic()
    rng = np.random.default_rng(0)
    image_sizes = metadata.get("image_sizes") or {}
    images = {}
    for camera in metadata["required_cameras"]:
        h, w = image_sizes.get(camera, [224, 224])
        pixels = rng.integers(0, 256, (int(h), int(w), 3), dtype=np.uint8)
        images[camera] = encode_jpeg(pixels)
    for step in range(2):
        decode_start = time.monotonic()
        decode_images(images, {**metadata, "image_sizes": {}})
        logger.info(
            "JPEG transport warmup step=%d decode_ms=%.3f images=%d",
            step + 1,
            (time.monotonic() - decode_start) * 1000,
            len(images),
        )
    logger.info("JPEG transport warmup complete total_ms=%.3f", (time.monotonic() - start) * 1000)


def _resolve_image_sizes(checkpoint_metadata: Mapping[str, Any], camera_names: list[str]) -> dict[str, list[int]]:
    explicit_sizes = checkpoint_metadata.get("image_sizes")
    default_size = checkpoint_metadata.get("image_size") or [224, 224]
    default_hw = [int(default_size[0]), int(default_size[1])]
    if isinstance(explicit_sizes, Mapping):
        return {
            camera: [int(explicit_sizes[camera][0]), int(explicit_sizes[camera][1])]
            if camera in explicit_sizes
            else list(default_hw)
            for camera in camera_names
        }
    return {camera: list(default_hw) for camera in camera_names}


def connection_metadata(
    policy_metadata: Mapping[str, Any] | None,
    image_encoding: str = "jpeg",
) -> MetadataOptions:
    """Derive G2 wire capabilities from the checkpoint contract and transport settings."""
    checkpoint_metadata = dict(policy_metadata or {})
    policy_contract = checkpoint_metadata.get("policy_contract")
    if not isinstance(policy_contract, Mapping) or not policy_contract:
        raise ValueError("G2 serving requires the checkpoint policy_contract; restore the checkpoint assets")
    arm = checkpoint_metadata.get("arm", "both")
    camera_names = checkpoint_metadata.get("required_cameras")
    if camera_names is None:
        camera_names = protocol.cameras_for_arm(arm)
    camera_names = list(camera_names)
    try:
        capabilities = policy_capabilities(
            policy_contract,
            camera_names,
            prompt=bool(checkpoint_metadata.get("requires_prompt", True)),
            reset=bool(checkpoint_metadata.get("reset_supported", False)),
        )
        action_horizon = policy_contract["timing"]["action_horizon"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Incomplete checkpoint policy_contract: {error}") from error
    declared_horizon = checkpoint_metadata.get("action_horizon", action_horizon)
    if declared_horizon != action_horizon:
        raise ValueError(
            f"Checkpoint action_horizon={declared_horizon} disagrees with policy_contract timing.action_horizon={action_horizon}"
        )
    extensions: dict[str, Any] = {"backend": "openpi", "response_mode": "full_chunk"}
    if checkpoint_metadata.get("policy_type"):
        extensions["policy_type"] = str(checkpoint_metadata["policy_type"])
    if checkpoint_metadata.get("checkpoint_id"):
        extensions["checkpoint_id"] = str(checkpoint_metadata["checkpoint_id"])
    rtc_supported = bool(checkpoint_metadata.get("rtc_supported", False))
    if rtc_supported:
        if "rtc_soft_overlap_steps" in checkpoint_metadata:
            extensions["rtc_soft_overlap_steps"] = checkpoint_metadata["rtc_soft_overlap_steps"]
        for rtc_key in (
            "rtc_prefix_attention_schedule",
            "rtc_max_guidance_weight",
            "rtc_prefix_weighting",
        ):
            if rtc_key in checkpoint_metadata and checkpoint_metadata[rtc_key] is not None:
                extensions[rtc_key] = checkpoint_metadata[rtc_key]
    return {
        **capabilities,
        "action_horizon": action_horizon,
        "arm": arm,
        "image_encoding": image_encoding,
        "required_cameras": camera_names,
        "image_resize": "letterbox",
        "image_sizes": _resolve_image_sizes(checkpoint_metadata, camera_names),
        "rtc_supported": rtc_supported,
        "extensions": extensions,
    }


class OpenPIBackend:
    """Convert canonical G2 observations to OpenPI keys; no wire dialect here."""

    def __init__(self, policy: Any, metadata: Metadata) -> None:
        self.policy, self.metadata = policy, metadata
        self._observation_spec = metadata["observation_spec"]

    def new_session(self):
        policy = self.policy.new_session() if hasattr(self.policy, "new_session") else self.policy
        return type(self)(policy, self.metadata)

    def reset(self):
        self.policy.reset()

    def infer(self, request: Observation) -> InferenceResult:
        spec = self._observation_spec
        obs = {"prompt": request["prompt"]}
        if spec["joint"]:
            obs["observation/joint"] = request["joint_state"]
            obs["observation/state"] = request["joint_state"]
        if spec["pose"]:
            obs["observation/pose"] = request["state"]
            obs.setdefault("observation/state", request["state"])
        if "observation_time_ns" in request:
            obs["observation/time_ns"] = request["observation_time_ns"]
        for name, value in request["context"].items():
            obs[f"observation/{name}"] = value
        if request["rtc_enabled"]:
            obs.update(rtc_enabled=True, inference_delay=request["inference_delay"])
            if request["prev_chunk_left_over"] is not None:
                obs["prev_chunk_left_over"] = request["prev_chunk_left_over"]
        # The shared runtime already selected current/history frames and decoded RGB.
        obs.update({CAMERA_OBSERVATION_KEYS[camera]: image for camera, image in request["images"].items()})
        result = dict(self.policy.infer(obs))
        # G2Policy already restored the full wire layout; PolicyServer validates it.
        result["actions"] = np.asarray(result["actions"], np.float32)
        return result


class G2PolicyServer(PolicyServer):
    def __init__(
        self,
        policy: Any,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: Mapping[str, Any] | None = None,
        image_encoding: str = "jpeg",
    ) -> None:
        native = dict(metadata or {})
        native["reset_supported"] = callable(getattr(policy, "reset", None))
        shared = protocol.build_metadata(**connection_metadata(native, image_encoding))
        super().__init__(OpenPIBackend(policy, shared), host=host, port=port, metadata=shared)

    async def run(self):
        _warmup_jpeg_transport(self._metadata)
        await super().run()
