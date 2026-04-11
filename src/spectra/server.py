"""Uvicorn entry point for the Spectra API.

Replaces the old `python -m spectra.app` (Gradio) with `python -m spectra.server`.
The Next.js frontend at ~/WebstormProjects/spectra-web is the new UI surface.

Usage:
    uv run python -m spectra.server                 # default 127.0.0.1:8000
    uv run python -m spectra.server --port 9000     # custom port
    SPECTRA_HOST=0.0.0.0 uv run python -m spectra.server  # bind LAN
"""

from __future__ import annotations

import argparse
import logging
import os

import uvicorn

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Spectra API server")
    parser.add_argument(
        "--host",
        default=os.environ.get("SPECTRA_HOST", "127.0.0.1"),
        help="Bind host (default: 127.0.0.1; export SPECTRA_HOST=0.0.0.0 for LAN)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("SPECTRA_PORT", "8000")),
        help="Bind port (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable uvicorn auto-reload on file changes (dev only).",
    )
    args = parser.parse_args()

    uvicorn.run(
        "spectra.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
