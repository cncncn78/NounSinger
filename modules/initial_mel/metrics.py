"""Objective metrics for structured-mel construction and diffusion A/B tests.

These metrics are shared by the builder evaluation script, the A/B comparison
script and the shallow diffusion step sweep.  Everything works on log-e mel
spectrograms (DiffSinger convention) and on F0 curves in Hz.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

#: mel band groups used in the reports (low / mid / high-mid / high)
MEL_BANDS: Tuple[Tuple[int, int, str], ...] = (
    (0, 32, 'low'), (32, 64, 'mid'), (64, 96, 'highmid'), (96, 128, 'high'),
)


def mel_l1(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.abs(pred - gt).mean())


def mel_l2(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(((pred - gt) ** 2).mean()))


def band_l1(pred: np.ndarray, gt: np.ndarray) -> Dict[str, float]:
    out = {}
    n_bins = pred.shape[-1]
    for lo, hi, name in MEL_BANDS:
        lo = min(lo, n_bins - 1)
        hi = min(hi, n_bins)
        out[name] = float(np.abs(pred[:, lo:hi] - gt[:, lo:hi]).mean())
        out[f'{name}_bias'] = float((pred[:, lo:hi] - gt[:, lo:hi]).mean())
    return out


def frame_energy(mel: np.ndarray) -> np.ndarray:
    """Mean log-mel value per frame (a proxy of loudness in the log domain)."""
    return mel.mean(axis=-1)


def energy_continuity(mel: np.ndarray, edge_frames: int = 2) -> Dict[str, float]:
    """Statistics of the frame-to-frame log energy step (boundary smoothness)."""
    e = frame_energy(mel)
    if edge_frames > 0:
        e = e[edge_frames:len(e) - edge_frames]
    if e.shape[0] < 2:
        return {'max_step': 0.0, 'p95_step': 0.0, 'mean_step': 0.0}
    steps = np.abs(np.diff(e))
    return {
        'max_step': float(steps.max()),
        'p95_step': float(np.percentile(steps, 95)),
        'mean_step': float(steps.mean()),
    }


def mel_spectral_flatness(mel: np.ndarray) -> float:
    """Spectral flatness of the linear mel energies (1 = noise, 0 = tonal)."""
    power = np.exp(mel)
    power = np.clip(power, 1e-9, None)
    geo = np.exp(np.log(power).mean(axis=-1))
    arith = power.mean(axis=-1)
    return float((geo / (arith + 1e-12)).mean())


def harmonic_peak_alignment(
        mel: np.ndarray,
        f0: np.ndarray,
        mel_center_freqs: np.ndarray,
        max_harmonic_hz: float = 1500.0,
        search_bins: int = 2,
        voiced_threshold: float = 50.0,
) -> Dict[str, float]:
    """Check whether the mel peaks follow ``n * F0``.

    For every voiced frame and every harmonic below ``max_harmonic_hz`` (where a
    mel filter can still resolve a single harmonic) the local peak of the mel row
    is compared to the expected mel bin.

    Returns:
        ``error_bins`` (mean absolute error in mel bins) and ``hit_rate``
        (fraction of harmonics whose peak is within one mel bin).
    """
    errors = []
    hits = 0
    total = 0
    for t in range(mel.shape[0]):
        f0_t = float(f0[t])
        if f0_t < voiced_threshold:
            continue
        row = mel[t]
        n = 1
        while n * f0_t <= max_harmonic_hz:
            freq = n * f0_t
            expected = int(np.argmin(np.abs(mel_center_freqs - freq)))
            lo = max(1, expected - search_bins)
            hi = min(len(row) - 1, expected + search_bins + 1)
            peak = int(np.argmax(row[lo:hi])) + lo
            error = abs(peak - expected)
            errors.append(error)
            hits += int(error <= 1)
            total += 1
            n += 1
    if not errors:
        return {'error_bins': float('nan'), 'hit_rate': float('nan'), 'count': 0}
    return {
        'error_bins': float(np.mean(errors)),
        'hit_rate': float(hits / max(1, total)),
        'count': int(total),
    }


def harmonicity(
        mel: np.ndarray,
        f0: np.ndarray,
        mel_center_freqs: np.ndarray,
        max_harmonic_hz: float = 4000.0,
        voiced_threshold: float = 50.0,
) -> float:
    """Harmonic-to-valley contrast of the mel spectrogram (dB).

    For each voiced frame the mel values at harmonic positions are compared to
    the values half-way between adjacent harmonics.  A high contrast means the
    harmonic comb is (still) present; a low contrast indicates a smeared,
    "electronic"/hollow or over-smoothed spectrogram.
    """
    contrasts = []
    for t in range(mel.shape[0]):
        f0_t = float(f0[t])
        if f0_t < voiced_threshold:
            continue
        row = mel[t]
        peak_vals = []
        valley_vals = []
        n = 1
        while (n + 0.5) * f0_t <= max_harmonic_hz:
            peak_bin = int(np.argmin(np.abs(mel_center_freqs - n * f0_t)))
            valley_bin = int(np.argmin(np.abs(mel_center_freqs - (n + 0.5) * f0_t)))
            peak_vals.append(row[min(peak_bin, len(row) - 1)])
            valley_vals.append(row[min(valley_bin, len(row) - 1)])
            n += 1
        if peak_vals:
            contrasts.append(np.mean(peak_vals) - np.mean(valley_vals))
    return float(np.mean(contrasts)) if contrasts else float('nan')


def envelope_correlation(pred: np.ndarray, gt: np.ndarray) -> float:
    """Pearson correlation of the frame-averaged mel envelopes (spectral shape)."""
    p = pred.mean(axis=0)
    g = gt.mean(axis=0)
    p = p - p.mean()
    g = g - g.mean()
    denom = (np.sqrt((p ** 2).sum()) * np.sqrt((g ** 2).sum()))
    if denom < 1e-9:
        return float('nan')
    return float((p * g).sum() / denom)


def harmonic_preservation_after_diffusion(
        diff_mel: np.ndarray,
        src_mel: np.ndarray,
        gt_mel: np.ndarray,
        f0: np.ndarray,
        mel_center_freqs: np.ndarray,
) -> Dict[str, float]:
    """How much harmonic structure survives the shallow diffusion.

    Compares the harmonic-to-valley contrast of the diffusion output with the
    source mel and with the ground truth.  ``survival`` = (diff - source) /
    (gt - source) is 0 if the diffusion destroyed the harmonic comb and 1 if it
    reached the ground truth contrast.
    """
    src = harmonicity(src_mel, f0, mel_center_freqs)
    gt = harmonicity(gt_mel, f0, mel_center_freqs)
    diff = harmonicity(diff_mel, f0, mel_center_freqs)
    denom = gt - src
    survival = float((diff - src) / denom) if abs(denom) > 1e-6 else float('nan')
    return {
        'source_harmonicity_db': src,
        'gt_harmonicity_db': gt,
        'diff_harmonicity_db': diff,
        'harmonic_survival': survival,
    }


def seam_score(mel: np.ndarray, mel2ph: np.ndarray, edge_frames: int = 2) -> Dict[str, float]:
    """Boundary "seam" score: energy step exactly at phoneme boundaries.

    A high value means audible stitching roughness ("接缝毛刺") at the phone
    boundaries of the generated mel.
    """
    boundaries = np.nonzero(np.diff(mel2ph) != 0)[0] + 1
    boundaries = boundaries[(boundaries > edge_frames) & (boundaries < mel.shape[0] - edge_frames)]
    e = frame_energy(mel)
    if len(boundaries) == 0:
        return {'seam_step': 0.0, 'seam_count': 0}
    steps = np.abs(e[boundaries] - e[boundaries - 1])
    return {'seam_step': float(steps.mean()), 'seam_max': float(steps.max()),
            'seam_count': int(len(boundaries))}


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Average a list of metric dicts (ignoring NaNs)."""
    out: Dict[str, float] = {}
    if not rows:
        return out
    keys = set()
    for row in rows:
        keys.update(row.keys())
    for key in sorted(keys):
        values = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
                values.append(float(value))
        if values:
            out[key] = float(np.mean(values))
    return out
