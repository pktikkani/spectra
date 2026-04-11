"""SAM 3.1 video tracker — true cross-frame tracking via Object Multiplex.

Different from sam.py:

  * sam.py        — facebook/sam3.1 image model. One frame in, masks out.
                    The pipeline.run() function calls this once per video frame.
                    Simpler but every frame is independent — no identity continuity.

  * sam_video.py  — facebook/sam3 video model. Session-based: you open a session
                    on a video buffer, add text prompts ONCE, then iterate
                    propagate_in_video_iterator() which yields per-frame masks
                    keyed by stable object_id. SAM 3.1 Object Multiplex is the
                    underlying speedup that makes this real-time on M4 Max.

When to use which:
  * Image model (sam.py)   → instrument reading, single-frame inspection.
  * Video model (this)     → personnel tracking, "worker #3 violated PPE
                              from 2:14 to 2:47" style audit logs.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Iterator

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# IMPORTANT: the video model lives at facebook/sam3 (the SAM3 repo includes
# both image and video heads under the same checkpoint). The 3.1 multiplex
# improvements ship in the same checkpoint when transformers >= the SAM 3.1
# integration cut. If a future split appears (e.g., facebook/sam3.1-video),
# update this constant.
DEFAULT_VIDEO_MODEL_ID = "facebook/sam3"


def _pick_device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@lru_cache(maxsize=1)
def _load_video_model(model_id: str):
    """Load SAM 3 video model + processor once per process."""
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    device = _pick_device()
    log.info("Loading SAM 3 video model (%s) on %s", model_id, device)

    # bfloat16 is the recommended dtype in the SAM 3 video docs. MPS supports
    # bfloat16 on M-series chips since macOS 14, fall back to float32 on CPU.
    dtype = None
    if device == "mps":
        dtype = torch.bfloat16
    elif device == "cuda":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    processor = Sam3VideoProcessor.from_pretrained(model_id)
    model = Sam3VideoModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    return model, processor, device


@dataclass
class TrackedFrame:
    """One frame's worth of tracker output, normalized to numpy + plain Python."""

    frame_idx: int
    object_ids: list[int] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)  # parallel to object_ids
    scores: list[float] = field(default_factory=list)


def _to_numpy_mask(t) -> np.ndarray:
    """Pull a torch mask off the device, threshold to bool, return HxW numpy."""
    arr = t.detach().to("cpu").numpy() if hasattr(t, "detach") else np.asarray(t)
    # SAM masks come back as logits or float probs depending on the head;
    # >0.0 covers both because logit 0 == prob 0.5 and float masks are already
    # in [0, 1] with the same threshold.
    return arr > 0.0


@contextmanager
def video_session(
    frames: list[Image.Image] | np.ndarray | str,
    *,
    model_id: str = DEFAULT_VIDEO_MODEL_ID,
):
    """Context manager that opens a SAM 3 video session and tears it down.

    Args:
        frames: Either a list of PIL Images, a HxWx3 numpy array stack
                (T, H, W, 3), or a path/URL string that transformers'
                load_video can handle.
        model_id: HF repo id for the SAM 3 video model.

    Yields:
        (model, processor, session) — caller adds prompts and iterates.
    """
    import torch

    model, processor, device = _load_video_model(model_id)

    # The processor accepts numpy arrays directly. Convert PIL list if needed.
    if isinstance(frames, list) and frames and isinstance(frames[0], Image.Image):
        frames = np.stack([np.asarray(f.convert("RGB")) for f in frames])

    dtype = torch.bfloat16 if device != "cpu" else torch.float32

    session = processor.init_video_session(
        video=frames,
        inference_device=device,
        processing_device="cpu",       # tokenizer + numpy work stays on CPU
        video_storage_device="cpu",    # spill frame buffer to CPU RAM, not VRAM
        dtype=dtype,
    )
    try:
        yield model, processor, session
    finally:
        # Sam3VideoModel sessions hold references to per-frame KV caches in
        # unified memory. Drop them explicitly so a long-running Gradio process
        # doesn't accumulate.
        try:
            session.close()  # type: ignore[attr-defined]
        except (AttributeError, Exception):  # noqa: BLE001
            pass


def track(
    frames: list[Image.Image] | np.ndarray | str,
    phrases: list[str],
    *,
    model_id: str = DEFAULT_VIDEO_MODEL_ID,
    max_frames: int | None = None,
) -> Iterator[TrackedFrame]:
    """Add text prompts and iterate per-frame tracker outputs.

    Args:
        frames: Frame source (see video_session).
        phrases: One or more concept phrases to track. Each becomes its own
                 add_text_prompt call so SAM creates distinct object groups
                 per phrase. Within a phrase, every matching instance gets a
                 stable object_id propagated by Object Multiplex.
        model_id: HF repo id.
        max_frames: Optional cap on iterator length.

    Yields:
        TrackedFrame per video frame.
    """
    if not phrases:
        return
        yield  # pragma: no cover  (makes function a generator even on early return)

    import torch

    with video_session(frames, model_id=model_id) as (model, processor, session):
        for phrase in phrases:
            # add_text_prompt mutates the session in-place AND returns it; we
            # don't need the return value but the docs example uses it so we
            # follow the pattern in case a future release changes semantics.
            session = processor.add_text_prompt(
                inference_session=session,
                text=phrase,
            )

        with torch.inference_mode():
            for output in model.propagate_in_video_iterator(
                inference_session=session,
                show_progress_bar=False,
            ):
                if max_frames is not None and output.frame_idx is not None:
                    if output.frame_idx >= max_frames:
                        break

                object_ids = list(output.object_ids or [])
                pred_masks = output.pred_masks  # (B, num_masks, H, W)

                masks_np: list[np.ndarray] = []
                scores: list[float] = []
                if pred_masks is not None and pred_masks.numel() > 0:
                    # First batch entry — we don't batch videos here.
                    per_obj = pred_masks[0]
                    for i in range(per_obj.shape[0]):
                        masks_np.append(_to_numpy_mask(per_obj[i]))

                    obj_logits = output.object_score_logits
                    if obj_logits is not None:
                        # Squash logits → prob via sigmoid for a friendly score.
                        probs = torch.sigmoid(obj_logits.detach().to("cpu").float())
                        scores = [float(probs[i]) for i in range(per_obj.shape[0])]
                    else:
                        scores = [1.0] * per_obj.shape[0]

                yield TrackedFrame(
                    frame_idx=int(output.frame_idx) if output.frame_idx is not None else -1,
                    object_ids=object_ids[: len(masks_np)],
                    masks=masks_np,
                    scores=scores,
                )
