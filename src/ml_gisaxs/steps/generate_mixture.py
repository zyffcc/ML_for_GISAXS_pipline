from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..pipeline import Context, Step, register_step


def _generate_gaussian(size: int, rng: np.random.Generator,
                       sigma1_range=(0.01, 0.5), sigma2_range=(0.01, 0.5)) -> np.ndarray:
    x = np.linspace(0, 1, size)
    y = np.linspace(0, 1, size)
    X, Y = np.meshgrid(x, y)
    mu1 = rng.uniform(0.0, 1.0)
    mu2 = rng.uniform(0.0, 1.0)
    s1 = rng.uniform(*sigma1_range)
    s2 = rng.uniform(*sigma2_range)
    rho = rng.uniform(0.0, 1.0)
    cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]], dtype=float)
    inv_cov = np.linalg.inv(cov)
    pos = np.stack([X - mu1, Y - mu2], axis=-1)
    g = np.exp(-0.5 * np.einsum("...i,ij,...j->...", pos, inv_cov, pos))
    g /= max(g.sum(), 1e-12)
    return g.astype(np.float32)


@register_step("generate_mixture")
class GenerateMixture(Step):
    """
    Create mixtures of hr_data_dict patterns using random Gaussian-mixture size distributions.

    Requires artifacts["hr_data_dict"]. Produces artifacts:
      - patterns: (N, H, W) float32
      - size_distributions: (N, S, S) float32 (S=size grid)

    Params:
      num_samples: total dataset size
      size: R,h grid size (inferred from context if not set)
      H, W: pattern size (default 256x256)
      components: number of Gaussians per mixture
      seed: RNG seed
    """

    def run(self, ctx: Context) -> None:
        hr: Dict[Tuple[int, int], np.ndarray] = ctx.artifacts.get("hr_data_dict")
        if not hr:
            raise ValueError("hr_data_dict missing. Add 'load_hr_dict' step earlier.")

        size = int(self.get("size", ctx.meta.get("hr_grid_size", 30)))
        H = int(self.get("H", 256))
        W = int(self.get("W", 256))
        num_samples = int(self.get("num_samples", 1024))
        components = int(self.get("components", 3))
        seed = self.get("seed")
        rng = np.random.default_rng(seed)

        patterns = np.zeros((num_samples, H, W), dtype=np.float32)
        dists = np.zeros((num_samples, size, size), dtype=np.float32)

        # Pre-pack hr arrays to speed up weighted sum
        hr_stack = np.stack([hr[(i, j)] for i in range(size) for j in range(size)], axis=0)
        hr_stack = hr_stack.reshape(size, size, H, W)

        for n in range(num_samples):
            weights = rng.dirichlet([1.0] * components).astype(np.float32)
            mixture = np.zeros((size, size), dtype=np.float32)
            for k in range(components):
                mixture += weights[k] * _generate_gaussian(size, rng,
                                                          sigma1_range=(0.01, 0.3),
                                                          sigma2_range=(0.01, 0.3))
            mixture /= max(mixture.sum(), 1e-12)
            dists[n] = mixture
            # Weighted sum over hr_stack
            # Broadcast (S,S,H,W) * (S,S) -> (H,W)
            patterns[n] = np.tensordot(mixture, hr_stack, axes=([0, 1], [0, 1]))

        ctx.artifacts["patterns"] = patterns
        ctx.artifacts["size_distributions"] = dists
        ctx.meta["num_samples"] = num_samples
        if self.save_key:
            ctx.artifacts[self.save_key] = {
                "patterns": patterns,
                "size_distributions": dists,
            }
