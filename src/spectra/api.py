"""FastAPI HTTP layer for Spectra.

Endpoints:

    GET    /api/health                   — liveness probe
    GET    /api/scenarios                — list scenarios + their VLM prompts
    GET    /api/footage                  — list local sample clips in footage/
    POST   /api/runs                     — start an async pipeline job
    GET    /api/runs                     — list recent jobs
    GET    /api/runs/{job_id}            — full job state + audit table rows
    GET    /api/runs/{job_id}/events     — Server-Sent Events progress stream
    GET    /api/runs/{job_id}/video      — annotated MP4 (range requests)
    GET    /api/runs/{job_id}/source     — original MP4 (range requests)
    DELETE /api/runs/{job_id}            — cancel/clean up
    POST   /api/instrument               — single-image instrument reading

The frontend (Next.js) lives in a sibling repo (~/WebstormProjects/spectra-web)
and consumes these endpoints over HTTP. CORS is open for localhost:3000 in
dev. Production deployments would terminate at a reverse proxy and skip CORS.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import observability
from .jobs import Job, JobStatus, registry, rehydrate_from_disk, stream_progress, submit
from .pipeline import PipelineConfig
from .schemas import RunReport, Severity
from .vlm import GOWNING_PROMPT, INSTRUMENT_PROMPT, MANUFACTURING_PROMPT, read_instrument

log = logging.getLogger(__name__)

# Filesystem layout. The API serves files from these directories — they
# resolve relative to whatever cwd uvicorn was launched from, which is
# typically the spectra repo root.
ROOT = Path.cwd()
FOOTAGE_DIR = ROOT / "footage"
OUTPUT_DIR = ROOT / "output"
UPLOAD_DIR = ROOT / "uploads"
SAMPLES_DIR = ROOT / "samples"
for d in (FOOTAGE_DIR, OUTPUT_DIR, UPLOAD_DIR, SAMPLES_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ----- Pydantic request/response models -------------------------------------
# These are the wire types the Next.js client codes against. Keep them
# distinct from the inner schemas in spectra.schemas so we can change the
# storage format without breaking clients (and vice versa).


class ScenarioInfo(BaseModel):
    id: Literal["gowning", "manufacturing", "instrument"]
    label: str
    description: str
    prompt: str


class FootageEntry(BaseModel):
    name: str
    path: str
    size_bytes: int
    fps: float
    duration_seconds: float
    width: int
    height: int


class RunRequest(BaseModel):
    scenario: Literal["gowning", "manufacturing"]
    source: str = Field(..., description="Path under footage/ or absolute path")
    vlm_hz: float = Field(default=1.0, ge=0.1, le=4.0)
    max_seconds: float = Field(default=15.0, ge=1.0, le=300.0)
    use_video_tracker: bool = False
    is_stream: bool = Field(
        default=False,
        description="True if source is an RTSP/HTTP URL handled by stream.py",
    )


class AuditRow(BaseModel):
    """One collapsed row in the audit log table.

    Built by the API from the RunReport so the frontend doesn't have to repeat
    the dedup logic. Same shape that used to live in app.py:_violations_table.
    """

    start_seconds: float
    end_seconds: float
    severity: str
    concept: str
    track_id: str
    duration_seconds: float
    rationale: str
    hit_count: int


class JobView(BaseModel):
    job_id: str
    scenario: str
    source: str
    status: str
    progress: dict[str, Any]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    violations: int = 0
    frames_processed: int = 0
    error: str | None = None
    output_video_path: str | None = None
    output_report_path: str | None = None
    audit_rows: list[AuditRow] = Field(default_factory=list)


class InstrumentResponse(BaseModel):
    captured_at: str
    readings: list[dict[str, Any]]


# ----- Audit collapsing logic (same as the old Gradio _violations_table) ----


def _first_sentence(text: str, max_len: int = 120) -> str:
    text = (text or "").strip()
    if not text:
        return "—"
    cap = text[: max_len + 1]
    for terminator in (". ", "! ", "? "):
        idx = cap.find(terminator)
        if 0 <= idx <= max_len:
            return text[: idx + 1].strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 1].rstrip() + "…"


@dataclass
class _Run:
    severity: str
    concept: str
    track_label: str
    start_s: float
    end_s: float
    count: int = 1
    best_rationale: str = ""


def _collapse_report(report: RunReport) -> list[AuditRow]:
    """Collapse the per-frame report into one row per continuous event.

    Adjacent findings with the same (severity, concept, track) merge into one
    row even when Gemma reworded the rationale on each VLM cycle. Two events
    are "adjacent" when the gap between them is < GAP_TOLERANCE_S.
    """
    GAP_TOLERANCE_S = 1.5
    runs: list[_Run] = []

    for fr in report.frame_reports:
        for c in fr.assessment.concepts:
            if c.severity == Severity.INFO:
                continue
            track_label = "—"
            for d in fr.detections:
                if d.concept == c.phrase and d.track_id is not None:
                    track_label = f"#{d.track_id}"
                    break

            severity = c.severity.value.upper()
            rationale = (c.rationale or "").strip()
            ts = fr.timestamp_seconds

            merged = False
            for r in reversed(runs):
                if (
                    r.severity == severity
                    and r.concept == c.phrase
                    and r.track_label == track_label
                    and (ts - r.end_s) <= GAP_TOLERANCE_S
                ):
                    r.end_s = ts
                    r.count += 1
                    if len(rationale) > len(r.best_rationale):
                        r.best_rationale = rationale
                    merged = True
                    break
                if r.end_s < ts - GAP_TOLERANCE_S:
                    break
            if not merged:
                runs.append(
                    _Run(
                        severity=severity,
                        concept=c.phrase,
                        track_label=track_label,
                        start_s=ts,
                        end_s=ts,
                        best_rationale=rationale,
                    )
                )

    return [
        AuditRow(
            start_seconds=round(r.start_s, 2),
            end_seconds=round(r.end_s, 2),
            severity=r.severity,
            concept=r.concept,
            track_id=r.track_label,
            duration_seconds=round(max(0.0, r.end_s - r.start_s), 2),
            rationale=_first_sentence(r.best_rationale),
            hit_count=r.count,
        )
        for r in runs
    ]


def _job_to_view(job: Job) -> JobView:
    """Build a wire-format JobView from a Job, including the collapsed audit table.

    `Job.to_dict()` includes a placeholder `audit_rows: []` so the SSE wire
    shape stays stable even before the run finishes. We override that
    placeholder here once we have the real RunReport to collapse.
    """
    base = job.to_dict()
    if job.report is not None:
        base["audit_rows"] = [r.model_dump() for r in _collapse_report(job.report)]
    return JobView(**base)


# ----- Video file streaming with HTTP Range support ------------------------
# The Next.js <video> tag issues Range requests when scrubbing — we have to
# honor them or the player can't seek. FileResponse doesn't do range; we
# implement it manually.


def _serve_range(path: Path, request: Request) -> Response:
    if not path.exists():
        raise HTTPException(404, f"file not found: {path}")
    file_size = path.stat().st_size
    range_header = request.headers.get("range")

    if range_header is None:
        return FileResponse(
            path,
            media_type="video/mp4",
            headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
        )

    # Parse "bytes=START-END"
    try:
        units, _, ranges = range_header.partition("=")
        start_s, _, end_s = ranges.partition("-")
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else file_size - 1
    except ValueError:
        raise HTTPException(416, "invalid Range header")  # noqa: B904
    end = min(end, file_size - 1)
    if start > end:
        raise HTTPException(416, "Range not satisfiable")
    chunk_size = end - start + 1

    def iterfile():
        with path.open("rb") as f:
            f.seek(start)
            remaining = chunk_size
            while remaining > 0:
                read_n = min(64 * 1024, remaining)
                data = f.read(read_n)
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(
        iterfile(),
        status_code=206,
        media_type="video/mp4",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(chunk_size),
        },
    )


# ----- App factory -----------------------------------------------------------


def create_app() -> FastAPI:
    observability.configure(service_name="spectra-api")

    # Restore the registry from disk so previously-completed runs survive
    # server restarts. Pure additive — only loads finished runs that have a
    # matching JSON in output/, never touches a live in-memory job.
    rehydrated = rehydrate_from_disk(OUTPUT_DIR)
    if rehydrated:
        log.info("Rehydrated %d previous run(s) from %s", rehydrated, OUTPUT_DIR)

    app = FastAPI(
        title="Spectra API",
        version="0.2.0",
        description="On-prem vision compliance pipeline (Gemma 4 + SAM 3) for regulated industries.",
    )

    # CORS for the Next.js dev server. In production this would be a single
    # origin or skipped entirely behind a reverse proxy.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges"],
    )

    observability.instrument_fastapi(app)

    # ---- routes ----

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "spectra-api",
            "version": "0.2.0",
            "logfire_enabled": observability._credentials_available(),
        }

    @app.get("/api/scenarios", response_model=list[ScenarioInfo])
    def scenarios() -> list[ScenarioInfo]:
        return [
            ScenarioInfo(
                id="gowning",
                label="Cleanroom & Gowning Compliance",
                description=(
                    "Detects missing PPE — face mask, hair cover, gloves, gown, "
                    "shoe covers — on personnel in controlled environments."
                ),
                prompt=GOWNING_PROMPT,
            ),
            ScenarioInfo(
                id="manufacturing",
                label="Industrial Shop-Floor Safety",
                description=(
                    "Detects missing PPE and unsafe conditions on factory floors, "
                    "assembly lines, and warehouses — hard hats, hi-vis vests, "
                    "machine guarding, unsafe proximity, exposed moving parts."
                ),
                prompt=MANUFACTURING_PROMPT,
            ),
            ScenarioInfo(
                id="instrument",
                label="Instrument Display Reading",
                description=(
                    "Reads HPLC, balance, spectrophotometer, and dissolution displays "
                    "into LIMS-ready JSON records. Single-image, no SAM required."
                ),
                prompt=INSTRUMENT_PROMPT,
            ),
        ]

    @app.get("/api/footage", response_model=list[FootageEntry])
    def list_footage() -> list[FootageEntry]:
        import cv2

        entries: list[FootageEntry] = []
        for p in sorted(FOOTAGE_DIR.glob("*.mp4")):
            try:
                cap = cv2.VideoCapture(str(p))
                fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                entries.append(
                    FootageEntry(
                        name=p.name,
                        path=str(p.relative_to(ROOT)),
                        size_bytes=p.stat().st_size,
                        fps=round(fps, 2),
                        duration_seconds=round(n / fps if fps else 0.0, 2),
                        width=w,
                        height=h,
                    )
                )
            except Exception as e:  # noqa: BLE001
                log.warning("Skipping unreadable footage %s: %s", p, e)
        return entries

    @app.post("/api/runs", response_model=JobView)
    async def start_run(req: RunRequest) -> JobView:
        # Resolve source path. Accept either a path under footage/ (the common
        # case for the demo) or an absolute path / RTSP URL.
        source = req.source
        if not req.is_stream:
            src_path = Path(source)
            if not src_path.is_absolute():
                src_path = ROOT / src_path
            if not src_path.exists():
                raise HTTPException(404, f"source not found: {req.source}")
            source = str(src_path)

        stamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
        suffix = "tracked" if req.use_video_tracker else "perframe"
        out_video = OUTPUT_DIR / f"{req.scenario}-{suffix}-{stamp}.mp4"
        out_report = OUTPUT_DIR / f"{req.scenario}-{suffix}-{stamp}.json"

        # Read the source's true fps so the max_seconds slider is honest.
        if not req.is_stream:
            import cv2

            cap = cv2.VideoCapture(source)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()
        else:
            fps = 30.0  # nominal for streams; stream.py respects every_n internally

        every_n = max(1, int(round(fps / max(0.1, req.vlm_hz))))
        max_frames = int(round(req.max_seconds * fps))

        cfg = PipelineConfig(
            scenario=req.scenario,
            vlm_every_n_frames=every_n,
            output_video_path=out_video,
            output_report_path=out_report,
            max_frames=max_frames,
            use_video_tracker=req.use_video_tracker,
        )

        job = await submit(req.scenario, source, cfg, is_stream=req.is_stream)
        return _job_to_view(job)

    @app.get("/api/runs", response_model=list[JobView])
    def list_runs(limit: int = 50) -> list[JobView]:
        return [_job_to_view(j) for j in registry.list_recent(limit=limit)]

    @app.get("/api/runs/{job_id}", response_model=JobView)
    def get_run(job_id: str) -> JobView:
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(404, f"job not found: {job_id}")
        return _job_to_view(job)

    @app.get("/api/runs/{job_id}/events")
    async def run_events(job_id: str) -> StreamingResponse:
        """Server-Sent Events stream of progress updates for a single job.

        Each event is a full JobView (same shape as GET /api/runs/{job_id})
        so the frontend can render the demo view without poll/SSE shape drift.
        """
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(404, f"job not found: {job_id}")

        async def event_source():
            async for _snapshot in stream_progress(job):
                # Always re-serialize through _job_to_view so audit_rows is
                # populated as the run progresses (the registry's to_dict
                # only knows the base shape).
                view = _job_to_view(job)
                yield f"data: {view.model_dump_json()}\n\n"

        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",  # disable proxy buffering
            },
        )

    @app.get("/api/runs/{job_id}/video")
    def run_video(job_id: str, request: Request) -> Response:
        job = registry.get(job_id)
        if job is None or job.output_video_path is None:
            raise HTTPException(404, "annotated video not available")
        return _serve_range(Path(job.output_video_path), request)

    @app.get("/api/runs/{job_id}/source")
    def run_source(job_id: str, request: Request) -> Response:
        job = registry.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        src = Path(job.source)
        if not src.exists():
            raise HTTPException(404, "source video not available")
        return _serve_range(src, request)

    @app.get("/api/runs/{job_id}/report")
    def run_report(job_id: str) -> Response:
        """Raw RunReport JSON for download / archival."""
        job = registry.get(job_id)
        if job is None or job.output_report_path is None:
            raise HTTPException(404, "report not available")
        return FileResponse(
            job.output_report_path,
            media_type="application/json",
            filename=Path(job.output_report_path).name,
        )

    @app.delete("/api/runs/{job_id}")
    async def delete_run(job_id: str) -> dict[str, bool]:
        ok = await registry.remove(job_id)
        if not ok:
            raise HTTPException(404, "job not found")
        return {"deleted": True}

    @app.post("/api/instrument", response_model=InstrumentResponse)
    async def instrument(file: UploadFile = File(...)) -> InstrumentResponse:
        """Single-image instrument reading. Pure VLM, no SAM, no async job —
        we run it inline because Gemma alone is fast enough (~3-5 sec)."""
        upload_path = UPLOAD_DIR / f"instrument-{uuid.uuid4().hex[:8]}-{file.filename}"
        with upload_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        from PIL import Image

        pil = Image.open(upload_path)
        readings = read_instrument(pil)
        return InstrumentResponse(
            captured_at=datetime.utcnow().isoformat() + "Z",
            readings=[r.model_dump() for r in readings],
        )

    return app


# Module-level app for `uvicorn spectra.api:app` discovery.
app = create_app()
