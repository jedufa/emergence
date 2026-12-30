"""Static spatial cue dropout, shared by Patch World and the C3 oracle."""

from __future__ import annotations

import hashlib

import numpy as np


WDL_DROPOUT_ALGORITHM = "static_site_splitmix64_v2"
_MASK = (1 << 64) - 1
_INCREMENT = np.uint64(0x9E3779B97F4A7C15)


def _mix(value):
    """SplitMix64 finalizer. Unsigned multiplication wraps modulo 2**64."""
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


def project_cue(
    cue: np.ndarray,
    dropout: float,
    seed: int,
    *,
    domain: str | None = None,
) -> np.ndarray:
    """Match native float32 inputs, including edge rates and invalid cues.

    Current and historical WDL views deliberately share a site mask. Delayed
    resource and waste families use separate, ordered UTF-8 domain names.
    """
    raw = np.asarray(cue, dtype=np.float32)
    values = np.nan_to_num(np.ascontiguousarray(raw), posinf=0.0, neginf=0.0)
    np.clip(values, 0.0, 1.0, out=values)
    rate = np.float32(dropout) if np.isfinite(dropout) else np.float32(0)
    if rate <= 0:
        return values
    if rate >= 1:
        return np.zeros_like(values)
    salt = 0 if domain is None else int.from_bytes(
        hashlib.sha256(domain.encode("utf-8")).digest()[:8], "big"
    )
    height, width = values.shape
    y = np.arange(height, dtype=np.uint64)[:, None]
    x = np.arange(width, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        key = _mix(np.uint64((int(seed) ^ salt) & _MASK) + _INCREMENT)
        sample = _mix(key ^ ((y << 32) | x)) >> 32
    values[sample < float(rate) * 2**32] = 0.0
    return values
