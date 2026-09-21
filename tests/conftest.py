"""Shared pytest setup."""

import os

# Must run before any test module imports numpy; see swarm_env/__init__.py.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
