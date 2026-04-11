"""Env-gated Pydantic Logfire setup.

Reads credentials from one of two places, in order:

    1. The Logfire CLI's stored project config at ~/.logfire/ (preferred).
       Set up once with:
           uv run logfire auth
           uv run logfire projects use allyouneed

    2. The LOGFIRE_TOKEN env var (or a .env file via python-dotenv autoload).
       Used as a fallback for headless deployments.

When NEITHER is present, every Logfire call becomes a no-op — zero overhead,
zero data leaving the machine. This is the on-prem privacy story: Logfire is
configured in dev/internal builds and NOT in client deployments.

Active project (as of April 2026): pktikkani/allyouneed (US region)
Dashboard: https://logfire-us.pydantic.dev/pktikkani/allyouneed

When configured, instruments:
    * FastAPI — every request, params, response code, latency
    * Pydantic models — validation events on the schemas
    * System metrics — CPU, memory, GPU memory if available

The instrumentation is additive on top of OpenTelemetry, so swapping Logfire
for any other OTel backend later is just an exporter change.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

log = logging.getLogger(__name__)

_CONFIGURED = False


def _load_dotenv() -> None:
    """Best-effort .env autoload. Silently noop if python-dotenv isn't installed."""
    try:
        from dotenv import load_dotenv

        # Look for a .env in the current working directory and walk up.
        load_dotenv()
    except ImportError:
        pass


def _credentials_available() -> bool:
    """True if either the CLI config or env token is present."""
    if os.environ.get("LOGFIRE_TOKEN", "").strip():
        return True
    cli_creds = os.path.expanduser("~/.logfire/default.toml")
    return os.path.exists(cli_creds)


def configure(*, service_name: str = "spectra-api") -> bool:
    """Configure Logfire if credentials are available.

    Returns True if Logfire was configured, False if it was a no-op.
    Idempotent — safe to call from multiple entry points.

    Credential sources, in order:
        1. ~/.logfire/default.toml (set up via `logfire auth` + `logfire projects use`)
        2. LOGFIRE_TOKEN env var or .env file
    """
    global _CONFIGURED
    if _CONFIGURED:
        return True

    _load_dotenv()
    if not _credentials_available():
        log.info(
            "Logfire credentials not found (no ~/.logfire/default.toml and "
            "no LOGFIRE_TOKEN) — observability is a no-op"
        )
        _CONFIGURED = True
        return False

    try:
        import logfire

        # `logfire.configure()` with no token argument auto-discovers from the
        # CLI's stored config at ~/.logfire/. If LOGFIRE_TOKEN is set in the
        # env it takes precedence (handled inside the SDK).
        logfire.configure(
            service_name=service_name,
            # Send the actual VLM/SAM prompts and responses to Logfire so we
            # can debug "why did Gemma not flag this frame" without re-running.
            # If you ever pipe sensitive client footage through, set this to
            # True or scrub at the application layer.
            scrubbing=False,
        )
        # Auto-instrument what we care about.
        try:
            logfire.instrument_pydantic()
        except Exception:  # noqa: BLE001
            pass
        try:
            logfire.instrument_system_metrics()
        except Exception:  # noqa: BLE001
            pass
        log.info(
            "Logfire configured for service=%s "
            "(project: pktikkani/allyouneed, region: us)",
            service_name,
        )
        _CONFIGURED = True
        return True
    except Exception as e:  # noqa: BLE001
        log.warning("Logfire configure failed (%s) — proceeding without observability", e)
        _CONFIGURED = True
        return False


def instrument_fastapi(app: "FastAPI") -> None:
    """Wrap a FastAPI app with Logfire request instrumentation.

    No-op if Logfire isn't configured.
    """
    if not _credentials_available():
        return
    try:
        import logfire

        logfire.instrument_fastapi(app, capture_headers=True)
        log.info("FastAPI instrumented with Logfire")
    except Exception as e:  # noqa: BLE001
        log.warning("FastAPI instrumentation failed: %s", e)


def span(name: str, **attrs):
    """Create a Logfire span if configured, else a context manager that does nothing.

    Usage:
        with observability.span("vlm.assess_frame", scenario="gowning"):
            ...
    """
    if not _CONFIGURED or not _credentials_available():
        from contextlib import nullcontext
        return nullcontext()
    try:
        import logfire

        return logfire.span(name, **attrs)
    except Exception:  # noqa: BLE001
        from contextlib import nullcontext
        return nullcontext()
