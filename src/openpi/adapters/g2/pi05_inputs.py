"""PI0.5 input conventions used by this adapter in training and deployment.

These are adapter conventions, not additional robot-state or action semantics.
Checkpoints record the layout explicitly so older models keep their native inputs.
"""

import numpy as np
from g2_policy_protocol.runtime.images import resize_rgb

FLAT_HISTORY = "pi05_flat_history_v1"


def image_contact_sheet(frames, size=(224, 224)):
    """Oldest-to-newest HWC frames -> one letterboxed uint8 image.

    The wire always carries individual frames. Composition belongs to the model
    adapter and must be identical for dataset samples and deployment requests.
    """
    frames = np.asarray(frames)
    if frames.ndim == 3:
        frames = frames[None]
    if frames.ndim != 4 or frames.shape[-1] != 3 or not len(frames):
        raise ValueError("PI05 images must be HWC frames or an ordered THWC history")
    if np.issubdtype(frames.dtype, np.floating):
        frames = np.clip(frames * 255, 0, 255).astype(np.uint8)
    return resize_rgb(np.concatenate([resize_rgb(frame, size) for frame in frames], axis=1), size)
