from __future__ import annotations

from typing import Optional

import numpy as np

from ..pipeline import Context, Step, register_step


@register_step("add_qr0_gaussian")
class AddQr0Gaussian(Step):
    """
    Add a Gaussian band at qr=0 (approximate as vertical stripe at detector center column).

    Inputs: expects artifacts["patterns"] or artifacts["patterns_preprocessed"]
    Outputs: artifacts["patterns_augmented"]

    Params:
      target: which artifact to read ("patterns_preprocessed" or "patterns")
      amplitude: scalar amplitude of the Gaussian
      sigma_px: standard deviation in pixels (horizontal direction)
      center_col: optional override for the center column; if None, use W//2
      seed: RNG seed for small amplitude jitter (optional)
    """

    def run(self, ctx: Context) -> None:
        target = self.get("target", "patterns_preprocessed")
        arr: Optional[np.ndarray] = ctx.artifacts.get(target)
        if arr is None:
            arr = ctx.artifacts.get("patterns")
        if arr is None:
            raise ValueError("No patterns found. Run mixture/preprocess steps first.")

        amplitude = float(self.get("amplitude", 0.1))
        sigma = float(self.get("sigma_px", 3.0))
        center_col = self.get("center_col")
        seed = self.get("seed")
        rng = np.random.default_rng(seed)

        N, H, W = arr.shape
        col0 = int(center_col) if center_col is not None else W // 2
        x = np.arange(W)
        gauss = np.exp(-0.5 * ((x - col0) / max(sigma, 1e-3)) ** 2).astype(np.float32)
        gauss = gauss / max(gauss.max(), 1e-6)

        out = arr.copy()
        for i in range(N):
            amp = amplitude * (0.9 + 0.2 * rng.random())
            out[i] += (amp * gauss)[None, :]

        ctx.artifacts["patterns_augmented"] = out
        if self.save_key:
            ctx.artifacts[self.save_key] = {"patterns_augmented": out}
