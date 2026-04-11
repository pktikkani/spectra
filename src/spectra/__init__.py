"""Spectra — on-prem vision compliance pipeline for regulated industries.

Two-stage pipeline:
    Gemma 4 (mlx-vlm)  →  reasons over the scene, emits concept phrases
    SAM 3.1 (PyTorch+MPS) →  segments + tracks every instance of those phrases

Pydantic AI is the typed glue between the two stages.
"""

__version__ = "0.1.0"
