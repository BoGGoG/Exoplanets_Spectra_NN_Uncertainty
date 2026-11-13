"""
Tests for ``source_jax`` (run in env ``exoplanets-jax``: ``python -m pytest tests_jax``).
Comparisons with PyTorch use full float32 matmul precision on both sides.
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from pathlib import Path

import jax

jax.config.update("jax_default_matmul_precision", "highest")

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
