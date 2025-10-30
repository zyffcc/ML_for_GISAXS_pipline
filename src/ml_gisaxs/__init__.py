"""
ml_gisaxs: A lightweight, configurable pipeline for GISAXS trainset generation.

This package provides:
- A small pipeline engine (Pipeline, Step) with a registry and config-driven execution
- Reusable, composable steps that operate on numpy arrays and metadata
- Checkpointing between steps so you can inspect results in a notebook

Usage typically goes through scripts/run_pipeline.py with a YAML config.
"""

__all__ = [
    "pipeline",
]
