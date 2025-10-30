from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Type

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None  # YAML optional; JSON also supported


# ---- Registry for steps ----
STEP_REGISTRY: Dict[str, Type["Step"]] = {}


def register_step(name: str) -> Callable[[Type["Step"]], Type["Step"]]:
    def _decorator(cls: Type["Step"]) -> Type["Step"]:
        STEP_REGISTRY[name] = cls
        cls.step_name = name
        return cls

    return _decorator


@dataclass
class Context:
    """Runtime context shared across steps.

    artifacts: Dict key -> in-memory artifact (e.g., numpy arrays, dicts)
    meta:     Small metadata (shapes, counts, params)
    out_dir:  Where to write checkpoints and outputs
    """

    artifacts: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    out_dir: str = "outputs"

    def save_npz(self, key: str, value: Any) -> Optional[str]:
        try:
            import numpy as np

            os.makedirs(self.out_dir, exist_ok=True)
            path = os.path.join(self.out_dir, f"{key}.npz")
            if isinstance(value, dict):
                np.savez_compressed(path, **value)  # type: ignore[arg-type]
            else:
                np.savez_compressed(path, data=value)  # type: ignore[arg-type]
            return path
        except Exception:
            return None


class Step:
    step_name: str = "step"

    def __init__(self, name: Optional[str] = None, save_key: Optional[str] = None, **kwargs: Any) -> None:
        self.name = name or self.step_name
        self.params = kwargs
        self.save_key = save_key  # if set, artifact saved to out_dir as npz

    def run(self, ctx: Context) -> None:  # pragma: no cover - to be implemented in subclasses
        raise NotImplementedError

    # Small helpers
    def get(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def _hash_params(self) -> str:
        s = json.dumps(self.params, sort_keys=True, default=str)
        return hashlib.md5(s.encode("utf-8")).hexdigest()  # nosec - content hash only


class Pipeline:
    def __init__(
        self,
        steps: List[Step],
        out_dir: str = "outputs",
        cache: bool = False,
    ) -> None:
        self.steps = steps
        self.out_dir = out_dir
        self.cache = cache

    @staticmethod
    def from_config(config: Dict[str, Any]) -> "Pipeline":
        out_dir = config.get("out_dir", "outputs")
        cache = bool(config.get("cache", False))
        step_cfgs = config.get("steps", [])
        steps: List[Step] = []
        for i, sc in enumerate(step_cfgs):
            stype = sc.get("type")
            name = sc.get("name") or f"step_{i:02d}_{stype}"
            params = sc.get("params", {})
            save_key = sc.get("save_key")
            cls = STEP_REGISTRY.get(stype)
            if not cls:
                raise ValueError(f"Unknown step type: {stype}")
            steps.append(cls(name=name, save_key=save_key, **params))
        return Pipeline(steps=steps, out_dir=out_dir, cache=cache)

    @staticmethod
    def load_config(path: str) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        lower = path.lower()
        if lower.endswith((".yaml", ".yml")):
            if yaml is not None:
                return yaml.safe_load(text)
            # Fallback to ruamel.yaml if available
            try:  # pragma: no cover
                import ruamel.yaml as ryaml  # type: ignore

                yaml_loader = ryaml.YAML(typ="safe")
                return yaml_loader.load(text)
            except Exception as e:  # pragma: no cover
                raise RuntimeError("YAML config provided but no YAML parser is available.") from e
        # Otherwise try JSON
        return json.loads(text)

    def run(self, initial_ctx: Optional[Context] = None) -> Context:
        ctx = initial_ctx or Context(out_dir=self.out_dir)
        ctx.out_dir = self.out_dir
        os.makedirs(ctx.out_dir, exist_ok=True)

        for step in self.steps:
            t0 = time.time()
            cache_hit = False
            cache_key = f"{step.name}-{step._hash_params()}"
            cache_file = os.path.join(self.out_dir, f".{cache_key}.done")
            if self.cache and os.path.exists(cache_file):
                cache_hit = True

            if not cache_hit:
                step.run(ctx)
                # Save checkpoint if requested
                if step.save_key and step.save_key in ctx.artifacts:
                    ctx.save_npz(step.save_key, ctx.artifacts[step.save_key])
                with open(cache_file, "w", encoding="utf-8") as f:
                    f.write("ok")

            ctx.meta[step.name] = {
                "params": step.params,
                "duration_s": round(time.time() - t0, 3),
                "cached": cache_hit,
            }
        return ctx


def build_pipeline_from_file(path: str) -> Pipeline:
    cfg = Pipeline.load_config(path)
    return Pipeline.from_config(cfg)
