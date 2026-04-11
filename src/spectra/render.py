"""Frame overlay rendering — turn SAM masks + VLM rationale into a demo image.

Kept separate from sam.py so the inference layer stays free of OpenCV imports
and the rendering layer can be swapped (e.g., for a React frontend later).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .schemas import DetectedInstance, Severity, SceneAssessment

# BGR (OpenCV order). Bright enough to read on any footage, distinct per severity.
SEVERITY_COLORS_BGR: dict[Severity, tuple[int, int, int]] = {
    Severity.INFO: (255, 200, 50),       # cyan-ish
    Severity.WARNING: (0, 200, 255),     # amber
    Severity.VIOLATION: (0, 60, 255),    # red
}

DEFAULT_COLOR_BGR = (0, 255, 0)  # green fallback


def _color_for_concept(concept: str, assessment: SceneAssessment) -> tuple[int, int, int]:
    """Look up severity from the VLM assessment so the box color matches."""
    for c in assessment.concepts:
        if c.phrase == concept:
            return SEVERITY_COLORS_BGR.get(c.severity, DEFAULT_COLOR_BGR)
    return DEFAULT_COLOR_BGR


def render_frame(
    frame: Image.Image,
    assessment: SceneAssessment,
    detections: list[DetectedInstance],
    masks: list[np.ndarray],
) -> Image.Image:
    """Composite mask overlays + bounding boxes + a top banner onto the frame.

    The banner shows the VLM scene summary; each box is labeled with the
    concept phrase and confidence. Mask alpha is 0.4 — visible without
    obscuring what the auditor needs to verify.
    """
    bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
    overlay = bgr.copy()

    for det, mask in zip(detections, masks):
        color = _color_for_concept(det.concept, assessment)

        # Mask fill — paint pixels where mask is True with the severity color,
        # then alpha-blend back over the frame.
        if mask.shape[:2] == bgr.shape[:2]:
            overlay[mask] = color

        x1, y1, x2, y2 = det.bbox_xyxy
        cv2.rectangle(bgr, (x1, y1), (x2, y2), color, 2)

        label = f"{det.concept} ({det.score:.2f})"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(bgr, (x1, y1 - lh - 6), (x1 + lw + 6, y1), color, -1)
        cv2.putText(
            bgr,
            label,
            (x1 + 3, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    bgr = cv2.addWeighted(overlay, 0.4, bgr, 0.6, 0)

    # Top banner with the VLM's one-line scene summary.
    if assessment.scene_summary:
        banner_h = 32
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1], banner_h), (30, 30, 30), -1)
        text = assessment.scene_summary[:100]
        cv2.putText(
            bgr,
            text,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
