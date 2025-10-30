from __future__ import annotations

from typing import Optional, Tuple
import os
import numpy as np

from ..pipeline import Context, Step, register_step


def _add_gaussian_noise(img: np.ndarray, snr_db: float, avoid_negative: bool = True, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    signal_power = np.mean(img**2)
    if signal_power <= 0:
        return img.copy()
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / max(snr_linear, 1e-6)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=img.shape)
    out = img + noise
    if avoid_negative:
        out = np.maximum(out, 0.0)
    return out.astype(np.float32)


def _log_and_normalize(img: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    out = np.log(img + eps)
    out -= out.min()
    denom = out.max() - out.min()
    if denom > 0:
        out /= denom
    return out.astype(np.float32)


def _apply_mask(img: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is None:
        return img
    out = img.copy()
    out[mask] = -1.0
    return out


def _crop(img: np.ndarray, crop: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    if not crop:
        return img
    top, right, bottom, left = crop
    H, W = img.shape[:2]
    r0, r1 = top, H - bottom
    c0, c1 = left, W - right
    r0 = max(0, min(r0, H))
    r1 = max(0, min(r1, H))
    c0 = max(0, min(c0, W))
    c1 = max(0, min(c1, W))
    return img[r0:r1, c0:c1]


@register_step("preprocess")
class Preprocess(Step):
    """
    Apply preprocessing to patterns in artifacts["patterns"].

    Ops include gaussian noise, log+normalize, optional mask and crop.

    Params:
      snr_min, snr_max: noise range in dB (uniform)
      log_normalize: bool
      mask_path: optional npy/npz path; if npz, use key 'mask' or first array
      crop: [top, right, bottom, left]
      seed: RNG seed
    """

    def run(self, ctx: Context) -> None:
        patterns: np.ndarray = ctx.artifacts.get("patterns")
        if patterns is None:
            raise ValueError("patterns missing. Ensure previous step produced it.")
        snr_min = float(self.get("snr_min", 30.0))
        snr_max = float(self.get("snr_max", 90.0))
        log_normalize = bool(self.get("log_normalize", True))
        crop = self.get("crop")
        mask_path = self.get("mask_path")
        seed = self.get("seed")
        rng = np.random.default_rng(seed)

        mask = None
        if mask_path and isinstance(mask_path, str) and mask_path and os.path.exists(mask_path):
            if mask_path.endswith('.npz'):
                npz = np.load(mask_path)
                if 'mask' in npz:
                    mask = np.array(npz['mask'])
                else:
                    # take first array
                    mask = np.array(npz[npz.files[0]])
            else:
                mask = np.load(mask_path)

        out = np.empty_like(patterns, dtype=np.float32)
        for i in range(patterns.shape[0]):
            snr = rng.uniform(snr_min, snr_max)
            img = _add_gaussian_noise(patterns[i], snr, avoid_negative=True, rng=rng)
            if log_normalize:
                img = _log_and_normalize(img)
            img = _apply_mask(img, mask)
            img = _crop(img, crop)
            out[i, : img.shape[0], : img.shape[1]] = 0.0
            out[i, : img.shape[0], : img.shape[1]] = img

        ctx.artifacts["patterns_preprocessed"] = out
        if self.save_key:
            ctx.artifacts[self.save_key] = {"patterns_preprocessed": out}
