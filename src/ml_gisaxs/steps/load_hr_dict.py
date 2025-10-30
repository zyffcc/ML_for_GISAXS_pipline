from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np

from ..pipeline import Context, Step, register_step


@register_step("load_hr_dict")
class LoadHRDict(Step):
    """
    Load or synthesize the high-resolution pattern dictionary hr_data_dict.

    Inputs: none
    Outputs:
      - artifacts["hr_data_dict"]: Dict[(i,j)] -> (H, W) numpy array
      - meta["hr_grid_size"]: int (size of R,h grid)

    Params:
      path: optional .npz file path produced previously with keys like "0_0", ...
      size: grid size (default 30). Used when synthesizing data if path is None
      H, W: pattern size (default 256x256)
      synth_seed: optional RNG seed for reproducibility when synthesizing
    """

    def run(self, ctx: Context) -> None:
        path = self.get("path")
        size = int(self.get("size", 30))
        H = int(self.get("H", 256))
        W = int(self.get("W", 256))
        seed = self.get("synth_seed")
        rng = np.random.default_rng(seed)

        hr_data_dict: Dict[Tuple[int, int], np.ndarray] = {}

        if path and os.path.exists(path):
            npz = np.load(path)
            # Expect keys like "i_j"
            for key in npz.files:
                if "_" in key:
                    i_str, j_str = key.split("_", 1)
                    try:
                        i = int(i_str)
                        j = int(j_str)
                    except ValueError:
                        continue
                    hr_data_dict[(i, j)] = np.array(npz[key])
            size = int(np.sqrt(len(hr_data_dict))) or size
        else:
            # Synthesize smooth-ish patterns as placeholders
            x = np.linspace(-1, 1, W)
            y = np.linspace(-1, 1, H)
            X, Y = np.meshgrid(x, y)
            for i in range(size):
                for j in range(size):
                    cx = (i / max(size - 1, 1)) * 0.8 - 0.4
                    cy = (j / max(size - 1, 1)) * 0.8 - 0.4
                    sigma = 0.1 + 0.25 * (i + j) / max(2 * size - 2, 1)
                    base = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma**2))
                    base += 0.05 * rng.standard_normal((H, W))
                    hr_data_dict[(i, j)] = base.astype(np.float32)

        ctx.artifacts["hr_data_dict"] = hr_data_dict
        ctx.meta["hr_grid_size"] = size
        if self.save_key:
            # flatten keys for saving
            save_dict = {f"{i}_{j}": v for (i, j), v in hr_data_dict.items()}
            ctx.artifacts[self.save_key] = save_dict
