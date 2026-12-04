"""Pitch helpers for the structured mel builder.

The structured mel builder needs the F0 curve of every frame (the sum of the
MIDI note frequency and the delta pitch predicted by the pitch model).  At
inference time DiffSinger's acoustic model only receives the final ``f0`` curve,
so the music-score base pitch is estimated from it for diagnostics and for the
optional delta-pitch input of the builder.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

MIDI_A4 = 69.0
FREQ_A4 = 440.0


def hz_to_midi(f0: Tensor) -> Tensor:
    return MIDI_A4 + 12.0 * torch.log2(f0.clamp(min=1e-6) / FREQ_A4)


def midi_to_hz(midi: Tensor) -> Tensor:
    return FREQ_A4 * torch.pow(torch.tensor(2.0, device=midi.device, dtype=midi.dtype), (midi - MIDI_A4) / 12.0)


def estimate_base_pitch_from_f0(
        f0: Tensor,
        voiced_threshold_hz: float = 30.0,
        smooth_width: int = 5,
) -> Tensor:
    """Estimate the music-score base pitch from the final F0 curve.

    The score pitch is approximated by quantizing the F0 curve to semitones and
    smoothing it over a few frames, which removes vibrato and micro-jitter while
    keeping the note-level melody.  ``f0 - base_pitch`` is then an estimate of the
    pitch model's delta pitch.

    Args:
        f0: ``[B, T]`` F0 curve in Hz.
        voiced_threshold_hz: frames below this F0 are treated as unvoiced.
        smooth_width: median-style smoothing width in frames.

    Returns:
        ``[B, T]`` base pitch in Hz (0 on unvoiced frames).
    """
    voiced = f0 > voiced_threshold_hz
    midi = hz_to_midi(f0)
    quantized = torch.round(midi)
    if smooth_width and smooth_width > 1:
        width = smooth_width if smooth_width % 2 == 1 else smooth_width + 1
        pad = width // 2
        kernel = torch.hann_window(width, periodic=False, device=f0.device, dtype=f0.dtype)
        kernel = kernel / kernel.sum()
        q = quantized.unsqueeze(1)
        q = F.pad(q, (pad, pad), mode='replicate')
        quantized = F.conv1d(q, kernel.view(1, 1, -1)).squeeze(1)
    base_pitch = midi_to_hz(quantized)
    return torch.where(voiced, base_pitch, torch.zeros_like(base_pitch))


def delta_pitch_semitones(f0: Tensor, base_pitch: Tensor) -> Tensor:
    """``12 * log2(f0 / base_pitch)`` in semitones (0 where unvoiced)."""
    return 12.0 * torch.log2(f0.clamp(min=1e-6) / base_pitch.clamp(min=1e-6))
