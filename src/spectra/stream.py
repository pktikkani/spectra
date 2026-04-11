"""Live RTSP / IP-camera ingestion.

This is the v0.2 hook that turns Spectra from "video file analyzer" into a
real on-prem monitoring agent. The contract is intentionally narrow:

    with rtsp_stream("rtsp://user:pass@10.0.0.7/Streaming/Channels/101") as cap:
        for frame_idx, pil_frame in cap.frames(max_frames=600, every_n=3):
            ... feed pipeline ...

Why a separate module:
    cv2.VideoCapture works on RTSP out of the box, but production camera
    streams need three things the file path doesn't:

      1. Reconnect on dropped TCP — IP cameras drop multiple times per hour.
      2. Frame skipping — we don't always want every frame; ~10 fps is plenty
         for compliance auditing and saves a ton of compute.
      3. Latency control — RTSP buffers can grow to several seconds; we set
         OPENCV_FFMPEG_CAPTURE_OPTIONS to prefer low-latency TCP.

For demo purposes you can just point this at a Pexels MP4 path and the same
loop works — it falls through to plain file capture.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Iterator

import cv2
from PIL import Image

log = logging.getLogger(__name__)

# Tell ffmpeg to use TCP (more reliable than UDP for cleanroom IP cameras)
# and request a tiny buffer size so we don't fall behind the wall clock.
# Set BEFORE the first cv2.VideoCapture call in this process.
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|max_delay;500000|buffer_size;1024000",
)


def _is_rtsp(uri: str) -> bool:
    return uri.lower().startswith(("rtsp://", "rtsps://", "http://", "https://"))


@contextmanager
def open_capture(source: str, *, reconnect_attempts: int = 3, reconnect_wait_s: float = 2.0):
    """Open a cv2.VideoCapture against a file or stream URI with retries."""
    cap = None
    last_err: Exception | None = None
    for attempt in range(reconnect_attempts):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if cap.isOpened():
            break
        cap.release()
        last_err = RuntimeError(f"Could not open {source} (attempt {attempt + 1})")
        log.warning("%s — retrying in %.1fs", last_err, reconnect_wait_s)
        time.sleep(reconnect_wait_s)
    else:
        raise last_err or RuntimeError(f"Could not open {source}")

    try:
        yield cap
    finally:
        cap.release()


def frames_from(
    source: str,
    *,
    max_frames: int | None = None,
    every_n: int = 1,
    reconnect_on_drop: bool = True,
) -> Iterator[tuple[int, Image.Image]]:
    """Yield `(frame_index, PIL.Image)` from a file path or RTSP URI.

    Args:
        source: Local path or RTSP/HTTP URL. RTSP triggers low-latency mode.
        max_frames: Stop after this many emitted frames (post-skip).
        every_n: Emit every Nth decoded frame. `every_n=3` at 30fps → 10fps out.
        reconnect_on_drop: For RTSP, transparently re-open the capture if the
                           remote side drops. Tries forever (until max_frames).
    """
    rtsp = _is_rtsp(source)
    emitted = 0
    decoded = 0

    while True:
        with open_capture(source) as cap:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    if rtsp and reconnect_on_drop:
                        log.warning("Stream %s dropped at decoded=%d, reconnecting", source, decoded)
                        break  # exit inner, outer while reopens
                    return

                decoded += 1
                if (decoded - 1) % every_n != 0:
                    continue

                yield emitted, Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                emitted += 1
                if max_frames is not None and emitted >= max_frames:
                    return
        # If we got here it's because of a reconnect. Loop reopens the capture.
        if not rtsp or not reconnect_on_drop:
            return
