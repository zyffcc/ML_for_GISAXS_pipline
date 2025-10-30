from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict

# Ensure local src is importable
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from ml_gisaxs.pipeline import Pipeline, build_pipeline_from_file, Context
# Import steps to populate the registry
import ml_gisaxs.steps  # noqa: F401
import numpy as np


def parse_overrides(sets: list[str]) -> Dict[str, Any]:
    """
    Parse --set key=value pairs with dotted keys into nested dict overrides.
    Example: steps.1.params.num_samples=64
    """
    overrides: Dict[str, Any] = {}
    for s in sets:
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        # try to json-parse the value
        try:
            v_parsed = json.loads(v)
        except Exception:
            v_parsed = v
        # place into nested dict by dots
        d = overrides
        parts = k.split(".")
        for p in parts[:-1]:
            if p.isdigit():
                p = int(p)  # type: ignore
            if p not in d or not isinstance(d[p], dict):
                d[p] = {}
            d = d[p]
        d[parts[-1]] = v_parsed
    return overrides


def deep_update(d: Dict[str, Any], u: Dict[str, Any]) -> Dict[str, Any]:
    for k, v in u.items():
        if isinstance(v, dict) and isinstance(d.get(k), dict):
            d[k] = deep_update(d[k], v)
        else:
            d[k] = v
    return d


def main() -> None:
    ap = argparse.ArgumentParser(description="Run ml_gisaxs pipeline from config")
    ap.add_argument("config", help="Path to YAML/JSON config")
    ap.add_argument("--out_dir", default=None, help="Override output directory")
    ap.add_argument("--cache", action="store_true", help="Enable step caching")
    ap.add_argument("--set", dest="sets", action="append", default=[], help="Override config values: key=value with dotted keys")
    args = ap.parse_args()

    cfg = Pipeline.load_config(args.config)
    if args.out_dir:
        cfg["out_dir"] = args.out_dir
    if args.cache:
        cfg["cache"] = True
    if args.sets:
        cfg = deep_update(cfg, parse_overrides(args.sets))

    pipe = Pipeline.from_config(cfg)
    ctx = pipe.run(Context(out_dir=cfg.get("out_dir", "outputs")))

    # Save a small summary
    meta_path = os.path.join(ctx.out_dir, "run_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(ctx.meta, f, indent=2)
    # Save a preview npz
    preview = {}
    for k in ("patterns", "size_distributions", "patterns_preprocessed", "patterns_augmented"):
        if k in ctx.artifacts:
            arr = ctx.artifacts[k]
            preview[k] = arr[:8]
    if preview:
        np.savez_compressed(os.path.join(ctx.out_dir, "preview.npz"), **preview)

    print(f"Pipeline completed. Outputs in: {ctx.out_dir}")


if __name__ == "__main__":
    main()
