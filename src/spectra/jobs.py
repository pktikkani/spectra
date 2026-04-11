"""In-process async job runner for Spectra pipeline runs.

Runs are long (5-10 minutes typical) so we cannot block the HTTP request that
kicks them off. The job runner accepts a job spec, schedules an asyncio task,
and exposes status/progress/result through a thread-safe registry.

For v1 this is in-memory only — when the FastAPI process restarts, run state
is lost (the JSON audit trails on disk persist, just the in-flight progress
state is gone). Production deployments would persist this in Postgres or
Redis. For demo/dev that's overkill.

Concurrency policy: one inference job at a time. The pipeline holds Gemma 4
and SAM 3 in MPS unified memory and running two in parallel would either OOM
or thrash. We enforce single-flight via an asyncio.Semaphore(1).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from .pipeline import PipelineConfig, run_dispatch, run_stream
from .schemas import RunReport

log = logging.getLogger(__name__)

# Single-flight gate. mlx-vlm + transformers MPS share unified memory and
# running two pipelines in parallel either OOMs or contends destructively.
_INFERENCE_GATE = asyncio.Semaphore(1)


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class JobProgress:
    """Snapshot of a job's progress for SSE / polling consumers."""

    frames_processed: int = 0
    frames_total: int = 0
    message: str = ""

    @property
    def percent(self) -> float:
        if self.frames_total <= 0:
            return 0.0
        return min(100.0, 100.0 * self.frames_processed / self.frames_total)


@dataclass
class Job:
    """One pipeline run, tracked by the registry."""

    job_id: str
    scenario: Literal["gowning", "manufacturing"]
    source: str
    config: PipelineConfig
    status: JobStatus = JobStatus.QUEUED
    progress: JobProgress = field(default_factory=JobProgress)
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    report: RunReport | None = None
    error: str | None = None
    # Output paths set by the pipeline (mirror PipelineConfig values).
    output_video_path: Path | None = None
    output_report_path: Path | None = None
    # asyncio events for SSE pumps to wake on every progress tick.
    _progress_event: asyncio.Event = field(default_factory=asyncio.Event)
    _terminal_event: asyncio.Event = field(default_factory=asyncio.Event)

    def to_dict(self) -> dict[str, Any]:
        # NB: this is the BASE shape — `audit_rows` is added by api._job_to_view
        # because collapsing a RunReport into rows is API-layer logic, not job
        # registry concern. SSE consumers must always go through _job_to_view.
        return {
            "job_id": self.job_id,
            "scenario": self.scenario,
            "source": self.source,
            "status": self.status.value,
            "progress": {
                "frames_processed": self.progress.frames_processed,
                "frames_total": self.progress.frames_total,
                "percent": round(self.progress.percent, 1),
                "message": self.progress.message,
            },
            "created_at": self.created_at.isoformat() + "Z",
            "started_at": (self.started_at.isoformat() + "Z") if self.started_at else None,
            "finished_at": (self.finished_at.isoformat() + "Z") if self.finished_at else None,
            "violations": self.report.violations if self.report else 0,
            "frames_processed": self.report.frames_processed if self.report else 0,
            "error": self.error,
            "output_video_path": str(self.output_video_path) if self.output_video_path else None,
            "output_report_path": str(self.output_report_path) if self.output_report_path else None,
            "audit_rows": [],  # always present so the wire shape is stable
        }


class JobRegistry:
    """Thread-safe registry of all jobs in this process."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = asyncio.Lock()

    async def add(self, job: Job) -> None:
        async with self._lock:
            self._jobs[job.job_id] = job

    def add_sync(self, job: Job) -> None:
        """Lock-free insert for boot-time rehydrate (no event loop running yet)."""
        self._jobs[job.job_id] = job

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def list_recent(self, limit: int = 50) -> list[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:limit]

    async def remove(self, job_id: str) -> bool:
        async with self._lock:
            return self._jobs.pop(job_id, None) is not None


# Module-level singleton registry. The FastAPI app imports this directly.
registry = JobRegistry()


# ───── disk rehydrate ────────────────────────────────────────────────────────


def rehydrate_from_disk(output_dir: Path) -> int:
    """Reconstruct registry entries from saved RunReport JSONs in output/.

    Called once at FastAPI startup so runs survive server restarts. The
    in-memory registry is the source of truth for live jobs; this populates
    it from disk for terminal (done) jobs only.

    File naming convention (set by api.start_run):
        {scenario}-{mode}-{YYYYMMDD-HHMMSS}.json
        {scenario}-{mode}-{YYYYMMDD-HHMMSS}.mp4   (sister annotated video)

    Returns the number of jobs added.
    """
    if not output_dir.exists():
        return 0

    added = 0
    for json_path in sorted(output_dir.glob("*-perframe-*.json")) + sorted(
        output_dir.glob("*-tracked-*.json")
    ):
        try:
            payload = json.loads(json_path.read_text())
            report = RunReport.model_validate(payload)
        except Exception as e:  # noqa: BLE001
            log.warning("rehydrate: skip %s (%s)", json_path.name, e)
            continue

        # Skip if a live job with this id is already in the registry —
        # the live one is authoritative.
        if registry.get(report.run_id) is not None:
            continue

        # Parse the filename to recover scenario + mode (perframe vs tracked).
        # Pattern: {scenario}-{mode}-{stamp}.json
        stem = json_path.stem
        parts = stem.split("-")
        if len(parts) < 4:
            continue
        scenario = parts[0]
        mode = parts[1]
        if scenario not in ("gowning", "manufacturing"):
            log.warning("rehydrate: unknown scenario %r in %s", scenario, json_path.name)
            continue

        # The sister MP4 lives next to the JSON with the same stem.
        mp4_path = json_path.with_suffix(".mp4")

        # Build a stub PipelineConfig — we don't re-run anything, we just
        # need the dataclass shape to attach to the Job.
        from .pipeline import PipelineConfig

        cfg = PipelineConfig(
            scenario=scenario,
            output_video_path=mp4_path if mp4_path.exists() else None,
            output_report_path=json_path,
            use_video_tracker=(mode == "tracked"),
        )

        job = Job(
            job_id=report.run_id,
            scenario=scenario,  # type: ignore[arg-type]
            source=report.source,
            config=cfg,
            status=JobStatus.DONE,
            progress=JobProgress(
                frames_processed=report.frames_processed,
                frames_total=report.frames_processed,
                message=f"Rehydrated from {json_path.name}",
            ),
            created_at=report.started_at,
            started_at=report.started_at,
            finished_at=report.finished_at,
            report=report,
            output_video_path=mp4_path if mp4_path.exists() else None,
            output_report_path=json_path,
        )
        # Mark the asyncio events as already-set so SSE consumers fire
        # once and exit cleanly. (We can't `set()` them outside an event
        # loop, but they're constructed in their default state which is
        # fine — any future SSE subscribe will see status=DONE and exit
        # via stream_progress's terminal-state path.)
        registry.add_sync(job)
        added += 1

    if added:
        log.info("rehydrated %d job(s) from %s", added, output_dir)
    return added


# Lazy import to avoid a circular import at module load time.
import json  # noqa: E402

from .schemas import RunReport  # noqa: E402


def _make_progress_callback(job: Job) -> callable:
    """Build the (current, total) -> None callback the pipeline expects."""

    def cb(current: int, total: int) -> None:
        job.progress.frames_processed = current
        job.progress.frames_total = total
        job.progress.message = f"Processing frame {current}/{total}"
        # Wake any SSE pumps waiting on this job.
        job._progress_event.set()
        job._progress_event.clear()

    return cb


async def _run_job(job: Job, *, is_stream: bool) -> None:
    """The actual coroutine wrapping a synchronous pipeline call.

    The pipeline is sync (PyTorch + mlx-vlm) so we run it in a default
    threadpool executor via asyncio.to_thread. That keeps the FastAPI event
    loop responsive while inference grinds away on a worker thread.
    """
    async with _INFERENCE_GATE:
        job.status = JobStatus.RUNNING
        job.started_at = datetime.utcnow()
        job._progress_event.set()
        job._progress_event.clear()
        log.info("Job %s starting (%s)", job.job_id, job.scenario)

        try:
            progress_cb = _make_progress_callback(job)
            if is_stream:
                report = await asyncio.to_thread(
                    run_stream, job.source, job.config, progress=progress_cb
                )
            else:
                report = await asyncio.to_thread(
                    run_dispatch, job.source, job.config, progress=progress_cb
                )
            job.report = report
            job.output_video_path = job.config.output_video_path
            job.output_report_path = job.config.output_report_path
            job.status = JobStatus.DONE
            log.info(
                "Job %s done — %d frames, %d violations",
                job.job_id,
                report.frames_processed,
                report.violations,
            )
        except Exception as e:  # noqa: BLE001
            log.exception("Job %s failed: %s", job.job_id, e)
            job.status = JobStatus.FAILED
            job.error = str(e)
        finally:
            job.finished_at = datetime.utcnow()
            job._terminal_event.set()
            job._progress_event.set()


async def submit(
    scenario: Literal["gowning", "manufacturing"],
    source: str,
    config: PipelineConfig,
    *,
    is_stream: bool = False,
) -> Job:
    """Create a job, register it, and schedule it on the event loop."""
    job = Job(
        job_id=str(uuid.uuid4())[:8],
        scenario=scenario,
        source=source,
        config=config,
    )
    await registry.add(job)
    asyncio.create_task(_run_job(job, is_stream=is_stream))
    return job


async def stream_progress(job: Job) -> AsyncIterator[dict[str, Any]]:
    """Async generator yielding progress snapshots until the job terminates.

    Used by the SSE endpoint. Emits one event immediately, then one on every
    progress tick, then a final event with the terminal status.
    """
    yield job.to_dict()
    while job.status not in (JobStatus.DONE, JobStatus.FAILED):
        try:
            await asyncio.wait_for(job._progress_event.wait(), timeout=2.0)
        except asyncio.TimeoutError:
            pass  # heartbeat — emit a snapshot anyway so the client knows we're alive
        yield job.to_dict()
    # One final emit so consumers see the terminal state.
    yield job.to_dict()
