"""Checkpoint restoration and robot output adaptation around the native Policy."""

import copy
import dataclasses
import logging
from pathlib import Path
from typing import Any

from g2_policy_protocol.contracts import policy as policy_contract
from g2_policy_protocol.processing.encoding import ActionCodec
import jax.numpy as jnp
from openpi_client import base_policy

from openpi import transforms as native_transforms
from openpi.adapters.g2 import bundle as g2_bundle
from openpi.adapters.g2 import config as g2_config
from openpi.adapters.g2 import transforms as g2_transforms
from openpi.adapters.g2.data import LeRobotG2DataConfig
from openpi.models import model as _model
from openpi.models import tokenizer as _tokenizer
from openpi.models.rtc import RTCConfig
from openpi.policies import policy as native_policy
from openpi.policies import policy_config as native_policy_config
from openpi.policies.policy import PolicyRecorder
from openpi.shared import download
from openpi.shared import normalize

logger = logging.getLogger(__name__)


class G2Policy(base_policy.BasePolicy):
    """Adapt decoded model actions to the full G2 wire layout, outside native inference."""

    def __init__(self, policy, settings):
        self._policy = policy
        self._settings = settings
        self._codec = ActionCodec(settings, self.metadata.get("arm", "both"))

    @property
    def metadata(self) -> dict:
        return self._policy.metadata

    def reset(self) -> None:
        self._policy.reset()

    def infer(self, obs: dict, *, noise=None) -> dict:
        context = self.prepare_observation(obs)
        result = self._policy.infer(context) if noise is None else self._policy.infer(context, noise=noise)
        result = dict(result)
        result["actions"] = self._codec.decode(result["actions"], context)
        return result

    def new_session(self):
        return G2Policy(self._policy, self._settings)

    def prepare_observation(self, obs):
        context = dict(obs)
        if "observation/state" in context:
            if policy_contract.uses_kind(self._settings, "pose"):
                context.setdefault("observation/pose", context["observation/state"])
            if policy_contract.uses_kind(self._settings, "joint"):
                context.setdefault("observation/joint", context.get("observation/joint", context["observation/state"]))
        return context


def _build_policy_metadata(
    policy_settings: dict[str, Any],
    *,
    arm: str,
    cameras: tuple[str, ...],
    image_size: list[int] | tuple[int, int] = (224, 224),
    policy_type: str = "pi05",
    checkpoint_id: str | None = None,
    base_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int]:
    action_dim, wire_dim = ActionCodec(policy_settings, arm).dimensions
    timing = policy_settings["timing"]
    metadata = {
        **(base_metadata or {}),
        "backend": "openpi",
        "policy_type": policy_type,
        "robot": "g2",
        "arm": arm,
        "action_dim": wire_dim,
        "model_action_dim": action_dim,
        "action_horizon": timing["action_horizon"],
        "policy_hz": timing["sample_hz"] / timing["stride_steps"],
        "policy_contract": copy.deepcopy(policy_settings),
        "required_cameras": list(g2_config.cameras_for_arm(arm, cameras)),
        "image_size": [int(image_size[0]), int(image_size[1])],
        "requires_joint_state": g2_config.needs_joint_state(policy_settings),
        "requires_prompt": True,
    }
    if checkpoint_id:
        metadata["checkpoint_id"] = checkpoint_id
    return metadata, action_dim


def _resolve_bundle_tokenizer_path(bundle_dir: Path, manifest: dict[str, Any]) -> Path | None:
    rel = manifest.get("tokenizer")
    if not rel:
        return None
    candidate = bundle_dir / rel
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Deploy bundle manifest declares tokenizer={rel!r}, but {candidate} does not exist"
    )


def _create_policy_from_bundle(
    bundle_dir: Path,
    *,
    repack_transforms: native_transforms.Group | None = None,
    sample_kwargs: dict[str, Any] | None = None,
    default_prompt: str | None = None,
    norm_stats: dict[str, native_transforms.NormStats] | None = None,
    pytorch_device: str | None = None,
    rtc_config: RTCConfig | None = None,
) -> G2Policy:
    """Restore a G2Policy purely from a deploy bundle, without constructing TrainConfig."""
    del pytorch_device  # G2 Pi05 bundles are JAX checkpoints.
    manifest = g2_bundle.read_manifest(bundle_dir)
    model_config = g2_bundle.build_model_config_from_manifest(manifest)
    if rtc_config is not None and model_config.model_type not in (_model.ModelType.PI0, _model.ModelType.PI05):
        raise ValueError("RTC requires a Pi0/Pi05 flow policy")

    arm = manifest["arm"]
    cameras = tuple(manifest["cameras"])
    policy_settings = copy.deepcopy(manifest["policy"])
    image_h, image_w = manifest["image_size"]
    input_layout = manifest["model"]["input_layout"]
    provenance = manifest.get("provenance") or {}
    exp_name = provenance.get("experiment_name")
    step = provenance.get("step")
    checkpoint_id = f"{exp_name}:step_{step}" if exp_name is not None and step is not None else bundle_dir.name

    metadata, action_dim = _build_policy_metadata(
        policy_settings,
        arm=arm,
        cameras=cameras,
        image_size=(image_h, image_w),
        policy_type=manifest["model"]["type"],
        checkpoint_id=checkpoint_id,
    )

    logger.info("Loading G2 deploy bundle from %s...", bundle_dir)
    model = model_config.load(_model.restore_params(bundle_dir / "params", dtype=jnp.bfloat16))
    loaded_norm_stats = norm_stats if norm_stats is not None else normalize.load(bundle_dir)
    use_quantile_norm = model_config.model_type != _model.ModelType.PI0
    tokenizer_path = _resolve_bundle_tokenizer_path(bundle_dir, manifest)

    repack = repack_transforms or native_transforms.Group()
    tokenizer = _tokenizer.PaligemmaTokenizer(model_config.max_token_len, tokenizer_path=tokenizer_path)

    policy = native_policy.Policy(
        model,
        transforms=[
            *repack.inputs,
            native_transforms.InjectDefaultPrompt(default_prompt),
            g2_transforms.G2Inputs(
                policy=policy_settings,
                arm=arm,
                cameras=cameras,
                input_layout=input_layout,
            ),
            native_transforms.Normalize(loaded_norm_stats, use_quantiles=use_quantile_norm),
            native_transforms.ResizeImages(image_h, image_w),
            native_transforms.TokenizePrompt(
                tokenizer,
                discrete_state_input=model_config.discrete_state_input,
            ),
            native_transforms.PadStatesAndActions(model_config.action_dim),
        ],
        output_transforms=[
            native_transforms.Unnormalize(loaded_norm_stats, use_quantiles=use_quantile_norm),
            g2_transforms.G2Outputs(action_dim=action_dim),
            *repack.outputs,
        ],
        sample_kwargs=sample_kwargs,
        metadata=metadata,
        is_pytorch=False,
        rtc_config=rtc_config,
    )
    return G2Policy(policy, policy_settings)


def create_trained_policy(checkpoint_dir, **kwargs) -> G2Policy:
    """Restore a G2 policy from either a deploy bundle or a legacy training checkpoint."""
    checkpoint_dir = Path(download.maybe_download(str(checkpoint_dir)))
    if g2_bundle.is_deploy_bundle(checkpoint_dir):
        return _create_policy_from_bundle(checkpoint_dir, **kwargs)

    snapshot = checkpoint_dir / "assets" / g2_config.CHECKPOINT_CONFIG
    if not snapshot.is_file():
        raise ValueError(
            f"G2 serving requires either {g2_bundle.MANIFEST_FILENAME} (deploy bundle) "
            f"or assets/{g2_config.CHECKPOINT_CONFIG} (training checkpoint) in {checkpoint_dir}"
        )
    payload = g2_config.read_yaml(snapshot)
    normalized_settings = g2_config.normalize_settings(payload["settings"])
    train_config = g2_config.build_train_config(
        normalized_settings,
        tuple(payload["extra_args"]),
        saved_asset_id=payload.get("asset_id"),
    )
    if not isinstance(train_config.data, LeRobotG2DataConfig):
        raise ValueError("The G2 policy loader requires a G2 data adapter")

    arm = train_config.data.arm
    settings = copy.deepcopy(train_config.data.policy)
    step: int | str = int(checkpoint_dir.name) if checkpoint_dir.name.isdecimal() else checkpoint_dir.name
    checkpoint_id = f"{normalized_settings['experiment']['name']}:step_{step}"
    img_size = list(normalized_settings["data"].get("image_size") or [224, 224])
    metadata, _ = _build_policy_metadata(
        settings,
        arm=arm,
        cameras=train_config.data.cameras,
        image_size=img_size,
        policy_type="pi05",
        checkpoint_id=checkpoint_id,
        base_metadata=train_config.policy_metadata,
    )
    configured = dataclasses.replace(
        train_config,
        policy_metadata=metadata,
        data=dataclasses.replace(
            train_config.data,
            assets=dataclasses.replace(
                train_config.data.assets,
                assets_dir=str(checkpoint_dir / "assets"),
            ),
        ),
    )
    return G2Policy(native_policy_config.create_trained_policy(configured, checkpoint_dir, **kwargs), settings)


class G2PolicyRecorder(PolicyRecorder):
    """Keep policy record paths separate for each connection."""

    def new_session(self):
        import uuid

        return G2PolicyRecorder(self._policy.new_session(), self._record_dir / uuid.uuid4().hex)
