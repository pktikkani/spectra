"""SAM 3 wrapper for text-prompted segmentation on Apple Silicon.

Uses HuggingFace transformers (built from git — required because SAM 3 lives
on `transformers main`, not yet in a stable PyPI release) with the MPS device
backend for hardware acceleration on M-series Macs.

API surface is intentionally tiny: `segment(image, phrases)` -> list of
`DetectedInstance`. The orchestrator calls this once per frame after the VLM
has produced its concept list.

We use the IMAGE model (`facebook/sam3`) rather than the video predictor
because the demo processes one frame at a time. Per-frame segmentation gives
the cleanest violation log; tracking is layered in `sam_video.py` via the
SAM 3 video session API.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from .schemas import DetectedInstance

if TYPE_CHECKING:
    import torch

log = logging.getLogger(__name__)

# NOTE: facebook/sam3.1 on HuggingFace currently ships only the raw Meta
# checkpoint, not the safetensors layout that `transformers` expects, so a
# `from_pretrained("facebook/sam3.1")` 404s on model.safetensors. The original
# facebook/sam3 repo (November 2025 release) has the proper transformers
# integration. SAM 3.1 is a drop-in checkpoint update under the same model
# class, so we use sam3 here and revisit when sam3.1 ships its safetensors.
DEFAULT_MODEL_ID = "facebook/sam3"

# Per-mask confidence floor. SAM 3 produces a score in [0, 1] per detection.
# 0.3 is the default the SAM3 docs use; raise it to cut false positives in
# noisy demo footage if needed.
DEFAULT_SCORE_THRESHOLD = 0.3


def _pick_device() -> str:
    """Prefer MPS on Apple Silicon, fall back to CPU. CUDA branch left for Linux."""
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def _load_model(model_id: str):
    """Load SAM 3.1 once per process. ~3GB download on first call."""
    import torch
    from transformers import Sam3Model, Sam3Processor

    device = _pick_device()
    log.info("Loading SAM 3 (%s) on %s", model_id, device)

    processor = Sam3Processor.from_pretrained(model_id)
    # float16 on MPS gives ~2x speed with no visible quality loss for masks.
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = Sam3Model.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    return model, processor, device


def segment(
    image: Image.Image,
    phrases: list[str],
    *,
    model_id: str = DEFAULT_MODEL_ID,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> tuple[list[DetectedInstance], list[np.ndarray]]:
    """Run SAM 3.1 on one image with one or more text prompts.

    Args:
        image: PIL Image (RGB).
        phrases: One short noun phrase per concept the VLM wants found.
        model_id: HF repo id, normally `facebook/sam3`.
        score_threshold: Drop masks below this confidence.

    Returns:
        (instances, masks) where:
            instances: validated DetectedInstance records (concept, score, bbox)
            masks:     parallel list of HxW binary numpy arrays, one per instance,
                       in the same image resolution. Used by render.py for overlay.
    """
    if not phrases:
        return [], []

    import torch

    model, processor, device = _load_model(model_id)

    instances: list[DetectedInstance] = []
    masks: list[np.ndarray] = []
    next_id = 0

    # SAM 3.1 takes one text prompt per forward pass. Loop is fine — Object
    # Multiplex's batching benefit is on the *tracker* side, not the image
    # detector. For 2-4 phrases per frame this is plenty fast on M4 Max.
    for phrase in phrases:
        inputs = processor(images=image, text=phrase, return_tensors="pt").to(device)

        with torch.inference_mode():
            outputs = model(**inputs)

        # Postprocess to image-resolution masks + scores + boxes.
        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=score_threshold,
            target_sizes=[(image.height, image.width)],
        )[0]

        scores = results.get("scores")
        boxes = results.get("boxes")
        seg_masks = results.get("masks")

        if scores is None or len(scores) == 0:
            continue

        for score, box, mask in zip(scores, boxes, seg_masks):
            score_f = float(score.item() if hasattr(score, "item") else score)
            if score_f < score_threshold:
                continue

            # Box is xyxy in image coords. Force to ints for downstream drawing.
            xyxy = box.tolist() if hasattr(box, "tolist") else list(box)
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)

            mask_np = mask.cpu().numpy() if hasattr(mask, "cpu") else np.asarray(mask)
            # Some heads return float masks — threshold to bool for cleanliness.
            if mask_np.dtype != np.bool_:
                mask_np = mask_np > 0.5

            instances.append(
                DetectedInstance(
                    concept=phrase,
                    instance_id=next_id,
                    score=score_f,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
            masks.append(mask_np)
            next_id += 1

    return instances, masks
