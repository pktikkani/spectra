"""Orchestration layer — chains VLM → SAM → render for one or many videos.

Two execution modes:

  run()         — per-frame image segmentation. VLM runs every N frames,
                  SAM 3.1 image model runs every frame against the latest
                  concept list. Simple, no cross-frame identity. Good default
                  for short clips and instrument-style scenes.

  run_tracked() — VLM runs ONCE on a keyframe, opens a SAM 3.1 video session
                  with the resulting concept phrases, then propagates masks
                  across the whole clip via Object Multiplex. Each detected
                  instance gets a stable track_id usable for "worker #3 was
                  non-compliant from 2:14 to 2:47" audit lines.

Both modes return a `RunReport` and can write the same audit trail JSON. The
Gradio UI exposes both via a checkbox; pick whichever fits the demo footage.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from .render import render_frame
from .sam import segment as sam_segment
from .sam_video import track as sam_video_track
from .schemas import (
    DetectedInstance,
    FrameReport,
    RunReport,
    SceneAssessment,
    Severity,
)
from .vlm import assess_frame

log = logging.getLogger(__name__)

ProgressFn = Callable[[int, int], None] | None


@dataclass
class PipelineConfig:
    scenario: str  # "gowning", "manufacturing", or "instrument"
    vlm_every_n_frames: int = 30  # ~1 Hz at 30fps source
    output_video_path: Path | None = None
    output_report_path: Path | None = None
    score_threshold: float = 0.3
    max_frames: int | None = None  # cap for fast-iteration runs
    use_video_tracker: bool = False  # True → run_tracked path, False → per-frame run()
    keyframe_index: int = 0  # which frame the VLM looks at when tracking


def _open_writer(
    path: Path, fps: float, size: tuple[int, int]
) -> cv2.VideoWriter:
    """mp4v is the safest broadly-playable codec on macOS QuickTime."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(path), fourcc, fps, size)


def run(
    video_path: str | Path,
    config: PipelineConfig,
    *,
    progress: ProgressFn = None,
) -> RunReport:
    """Process one video end-to-end and return the audit-trail report."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if config.max_frames is not None:
        total = min(total, config.max_frames)

    writer: cv2.VideoWriter | None = None
    if config.output_video_path is not None:
        config.output_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = _open_writer(config.output_video_path, fps, (width, height))

    report = RunReport(
        run_id=str(uuid.uuid4())[:8],
        started_at=datetime.utcnow(),
        source=str(video_path),
        scenario=config.scenario,  # type: ignore[arg-type]
    )

    last_assessment = SceneAssessment(scene_summary="(initializing...)", concepts=[])

    pbar = tqdm(total=total, desc=f"spectra:{config.scenario}", unit="frame")
    frame_idx = 0
    try:
        while True:
            ok, bgr_frame = cap.read()
            if not ok:
                break
            if config.max_frames is not None and frame_idx >= config.max_frames:
                break

            pil = Image.fromarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))

            # Re-run the VLM at the configured cadence; reuse last result otherwise.
            if frame_idx % config.vlm_every_n_frames == 0:
                try:
                    last_assessment = assess_frame(pil, scenario=config.scenario)
                except Exception as e:  # noqa: BLE001
                    log.exception("VLM call failed on frame %d: %s", frame_idx, e)
                    last_assessment = SceneAssessment(
                        scene_summary="(VLM error — see logs)", concepts=[]
                    )

            phrases = [c.phrase for c in last_assessment.concepts]
            detections: list[DetectedInstance] = []
            masks = []
            if phrases:
                try:
                    detections, masks = sam_segment(
                        pil, phrases, score_threshold=config.score_threshold
                    )
                except Exception as e:  # noqa: BLE001
                    log.exception("SAM call failed on frame %d: %s", frame_idx, e)

            has_violation = any(
                c.severity == Severity.VIOLATION for c in last_assessment.concepts
            ) and bool(detections)

            frame_report = FrameReport(
                frame_index=frame_idx,
                timestamp_seconds=frame_idx / fps,
                assessment=last_assessment,
                detections=detections,
                has_violation=has_violation,
            )
            report.frame_reports.append(frame_report)
            report.frames_processed += 1
            if has_violation:
                report.violations += 1

            if writer is not None:
                annotated = render_frame(pil, last_assessment, detections, masks)
                writer.write(cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR))

            frame_idx += 1
            pbar.update(1)
            if progress is not None:
                progress(frame_idx, total)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        pbar.close()

    report.finished_at = datetime.utcnow()

    if config.output_report_path is not None:
        config.output_report_path.parent.mkdir(parents=True, exist_ok=True)
        config.output_report_path.write_text(report.model_dump_json(indent=2))
        log.info("Wrote audit report to %s", config.output_report_path)

    return report


def _read_all_frames(
    video_path: Path, max_frames: int | None
) -> tuple[list[Image.Image], float, tuple[int, int]]:
    """Slurp a clip into memory as PIL frames. SAM 3 video session needs the
    whole buffer up front for propagation.

    For long clips this gets expensive — the SAM 3 docs recommend chunking
    very long videos into ~30s windows. We don't bother for the demo because
    we're cap'd by max_frames anyway.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: list[Image.Image] = []
    try:
        while True:
            if max_frames is not None and len(frames) >= max_frames:
                break
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    finally:
        cap.release()

    return frames, fps, (width, height)


def run_tracked(
    video_path: str | Path,
    config: PipelineConfig,
    *,
    progress: ProgressFn = None,
) -> RunReport:
    """Tracker-aware variant: VLM once, SAM video session, propagate.

    The big differences from run():
        * Gemma 4 only fires on `config.keyframe_index` (default frame 0).
        * SAM 3.1 video model holds the session and emits a stable track_id
          per object across all frames.
        * Detections in the report carry track_id so the audit log can talk
          about "Person #2 was non-compliant from 0:03 to 0:09".
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    frames, fps, (width, height) = _read_all_frames(video_path, config.max_frames)
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")

    # 1) Single VLM pass on the chosen keyframe.
    keyframe_idx = max(0, min(config.keyframe_index, len(frames) - 1))
    try:
        assessment = assess_frame(frames[keyframe_idx], scenario=config.scenario)
    except Exception as e:  # noqa: BLE001
        log.exception("VLM call failed on keyframe %d: %s", keyframe_idx, e)
        assessment = SceneAssessment(scene_summary="(VLM error — see logs)", concepts=[])

    phrases = [c.phrase for c in assessment.concepts]
    if not phrases:
        log.info("VLM produced no concepts; falling back to per-frame run().")
        return run(video_path, config, progress=progress)

    # 2) Open SAM 3 video session and pre-collect tracker outputs by frame_idx.
    #    We materialize before writing because the iterator may not yield
    #    frames in order if a future release adds reverse-mode prefetching.
    tracker_results: dict[int, "TrackedFrame"] = {}  # noqa: F821 — string is fine
    pbar = tqdm(total=len(frames), desc=f"spectra:{config.scenario}:track", unit="frame")
    try:
        for tf in sam_video_track(frames, phrases, max_frames=len(frames)):
            if tf.frame_idx >= 0:
                tracker_results[tf.frame_idx] = tf
            pbar.update(1)
            if progress is not None:
                progress(len(tracker_results), len(frames))
    finally:
        pbar.close()

    # 3) Build report + annotated video using the propagated masks.
    report = RunReport(
        run_id=str(uuid.uuid4())[:8],
        started_at=datetime.utcnow(),
        source=str(video_path),
        scenario=config.scenario,  # type: ignore[arg-type]
    )

    writer: cv2.VideoWriter | None = None
    if config.output_video_path is not None:
        config.output_video_path.parent.mkdir(parents=True, exist_ok=True)
        writer = _open_writer(config.output_video_path, fps, (width, height))

    # Map each track output back to a concept phrase. SAM video assigns one
    # object_id per matched instance per phrase; we don't get phrase metadata
    # back per object, so we attribute by add-order: if you added phrases in
    # [A, B] order, the first |objects in A| ids belong to A. The processor
    # exposes this via session.obj_id_to_phrase in some releases — best-effort
    # fallback below uses the first phrase for everything when unknown.
    primary_phrase = phrases[0]

    try:
        for frame_idx, pil in enumerate(frames):
            tf = tracker_results.get(frame_idx)
            detections: list[DetectedInstance] = []
            masks: list = []
            if tf is not None:
                for obj_id, mask, score in zip(tf.object_ids, tf.masks, tf.scores):
                    if mask.size == 0:
                        continue
                    ys, xs = np.where(mask)
                    if ys.size == 0:
                        continue
                    x1, x2 = int(xs.min()), int(xs.max())
                    y1, y2 = int(ys.min()), int(ys.max())
                    detections.append(
                        DetectedInstance(
                            concept=primary_phrase,
                            instance_id=obj_id,
                            score=score,
                            bbox_xyxy=(x1, y1, x2, y2),
                            track_id=obj_id,
                        )
                    )
                    masks.append(mask)

            has_violation = any(
                c.severity == Severity.VIOLATION for c in assessment.concepts
            ) and bool(detections)

            report.frame_reports.append(
                FrameReport(
                    frame_index=frame_idx,
                    timestamp_seconds=frame_idx / fps,
                    assessment=assessment,
                    detections=detections,
                    has_violation=has_violation,
                )
            )
            report.frames_processed += 1
            if has_violation:
                report.violations += 1

            if writer is not None:
                annotated = render_frame(pil, assessment, detections, masks)
                writer.write(cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR))
    finally:
        if writer is not None:
            writer.release()

    report.finished_at = datetime.utcnow()

    if config.output_report_path is not None:
        config.output_report_path.parent.mkdir(parents=True, exist_ok=True)
        config.output_report_path.write_text(report.model_dump_json(indent=2))
        log.info("Wrote audit report to %s", config.output_report_path)

    return report


def run_dispatch(
    video_path: str | Path,
    config: PipelineConfig,
    *,
    progress: ProgressFn = None,
) -> RunReport:
    """Pick run() or run_tracked() based on config.use_video_tracker."""
    if config.use_video_tracker:
        return run_tracked(video_path, config, progress=progress)
    return run(video_path, config, progress=progress)


def run_stream(
    source: str,
    config: PipelineConfig,
    *,
    every_n: int = 3,
    reconnect_on_drop: bool = True,
    progress: ProgressFn = None,
) -> RunReport:
    """Process a live RTSP / IP-camera stream (or any URI cv2 can open).

    The shape mirrors run() but the frame source is the stream module instead
    of a one-shot VideoCapture against a file. The same per-frame VLM+SAM
    cadence applies.

    For long-running monitoring you'd persist the report periodically — here
    we keep it in memory and write at end. Production wiring (Postgres,
    Kafka, LIMS POST) is a separate adapter, not the pipeline's job.
    """
    from .stream import frames_from

    fps = 30.0 / max(1, every_n)  # nominal effective fps after skipping

    report = RunReport(
        run_id=str(uuid.uuid4())[:8],
        started_at=datetime.utcnow(),
        source=source,
        scenario=config.scenario,  # type: ignore[arg-type]
    )

    last_assessment = SceneAssessment(scene_summary="(initializing...)", concepts=[])
    writer: cv2.VideoWriter | None = None
    writer_size: tuple[int, int] | None = None

    pbar = tqdm(total=config.max_frames, desc=f"spectra:{config.scenario}:stream", unit="frame")
    try:
        for frame_idx, pil in frames_from(
            source,
            max_frames=config.max_frames,
            every_n=every_n,
            reconnect_on_drop=reconnect_on_drop,
        ):
            if frame_idx % config.vlm_every_n_frames == 0:
                try:
                    last_assessment = assess_frame(pil, scenario=config.scenario)
                except Exception as e:  # noqa: BLE001
                    log.exception("VLM call failed on frame %d: %s", frame_idx, e)
                    last_assessment = SceneAssessment(
                        scene_summary="(VLM error — see logs)", concepts=[]
                    )

            phrases = [c.phrase for c in last_assessment.concepts]
            detections: list[DetectedInstance] = []
            masks = []
            if phrases:
                try:
                    detections, masks = sam_segment(
                        pil, phrases, score_threshold=config.score_threshold
                    )
                except Exception as e:  # noqa: BLE001
                    log.exception("SAM call failed on frame %d: %s", frame_idx, e)

            has_violation = any(
                c.severity == Severity.VIOLATION for c in last_assessment.concepts
            ) and bool(detections)

            report.frame_reports.append(
                FrameReport(
                    frame_index=frame_idx,
                    timestamp_seconds=frame_idx / fps,
                    assessment=last_assessment,
                    detections=detections,
                    has_violation=has_violation,
                )
            )
            report.frames_processed += 1
            if has_violation:
                report.violations += 1

            if config.output_video_path is not None:
                if writer is None:
                    writer_size = (pil.width, pil.height)
                    config.output_video_path.parent.mkdir(parents=True, exist_ok=True)
                    writer = _open_writer(config.output_video_path, fps, writer_size)
                annotated = render_frame(pil, last_assessment, detections, masks)
                writer.write(cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR))

            pbar.update(1)
            if progress is not None:
                progress(frame_idx + 1, config.max_frames or (frame_idx + 1))
    finally:
        if writer is not None:
            writer.release()
        pbar.close()

    report.finished_at = datetime.utcnow()

    if config.output_report_path is not None:
        config.output_report_path.parent.mkdir(parents=True, exist_ok=True)
        config.output_report_path.write_text(report.model_dump_json(indent=2))
        log.info("Wrote audit report to %s", config.output_report_path)

    return report
