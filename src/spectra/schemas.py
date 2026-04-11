"""Pydantic schemas — typed contract between the VLM and the segmenter.

Every stage of the pipeline produces one of these dataclass-style records so
the orchestration layer can validate, log, and route data without ambiguity.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    VIOLATION = "violation"


class ConceptPrompt(BaseModel):
    """A single noun-phrase the VLM wants SAM to find in the frame.

    Example: ConceptPrompt(phrase="person without face mask", severity=VIOLATION)
    The phrase becomes the literal text prompt fed to SAM 3.1.
    """

    phrase: str = Field(
        ...,
        description="Short noun phrase suitable as a SAM 3 text prompt",
        min_length=2,
        max_length=120,
    )
    severity: Severity = Severity.INFO
    rationale: str = Field(
        default="",
        description="Why the VLM flagged this — used in the violation log, never sent to SAM",
        max_length=400,
    )


class SceneAssessment(BaseModel):
    """Structured output from the Gemma 4 VLM stage.

    The VLM looks at one frame, describes what it sees in plain language, then
    emits a list of concept phrases SAM should segment. Severity lets the
    orchestrator decide whether to alert, log, or ignore.
    """

    scene_summary: str = Field(
        ..., description="One-sentence description of what is happening in the frame"
    )
    concepts: list[ConceptPrompt] = Field(
        default_factory=list,
        description="Things SAM should find. Empty list = nothing of interest.",
    )


class DetectedInstance(BaseModel):
    """One mask SAM 3.1 returned for a given concept phrase.

    `instance_id` is unique within a single frame. `track_id` is stable across
    frames when the video tracker (sam_video.py) is used — same person/object
    keeps the same track_id even if they move or get briefly occluded. When
    the per-frame image model (sam.py) is used, `track_id` is None.
    """

    concept: str
    instance_id: int
    score: float = Field(..., ge=0.0, le=1.0)
    bbox_xyxy: tuple[int, int, int, int]
    track_id: int | None = None


class FrameReport(BaseModel):
    """Everything the pipeline knows about a single video frame."""

    frame_index: int
    timestamp_seconds: float
    assessment: SceneAssessment
    detections: list[DetectedInstance] = Field(default_factory=list)
    has_violation: bool = False


class RunReport(BaseModel):
    """Top-level audit-trail record for one full demo run."""

    run_id: str
    started_at: datetime
    finished_at: datetime | None = None
    source: str
    scenario: Literal["gowning", "manufacturing", "instrument"]
    frames_processed: int = 0
    violations: int = 0
    frame_reports: list[FrameReport] = Field(default_factory=list)


class InstrumentReading(BaseModel):
    """Structured output for instrument display reading (LIMS-ready record).

    Filled in by the VLM when it reads an HPLC chromatogram, balance display,
    spectrophotometer, dissolution apparatus, etc. The whole point is that
    this Pydantic record can be POSTed straight to a LIMS API or written to
    a CSV that QC reviews — no human transcription, no data integrity gap.
    """

    instrument_type: str = Field(
        ..., description="HPLC, balance, spectrophotometer, pH meter, etc."
    )
    parameter: str = Field(
        ..., description="What is being measured (assay, weight, pH, ...)"
    )
    value: str = Field(..., description="Raw value as displayed")
    unit: str = Field(default="", description="Unit if visible (mg, %, AU, ...)")
    in_specification: bool | None = Field(
        default=None,
        description="True if VLM can confirm value is within spec, False if "
        "out-of-spec, None if no spec is visible on screen",
    )
    spec_range: str = Field(
        default="",
        description="Spec range if visible on screen (e.g., '95.0 - 105.0%')",
    )
    rationale: str = Field(default="", max_length=400)


class InstrumentReport(BaseModel):
    """Audit-trail record for an instrument reading session."""

    run_id: str
    captured_at: datetime
    source: str
    readings: list[InstrumentReading] = Field(default_factory=list)
