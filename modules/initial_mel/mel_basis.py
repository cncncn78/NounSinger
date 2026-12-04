"""Mel-domain projection utilities.

Everything in this package works **directly in the mel-spectrogram domain**.
No waveform is ever synthesized (in particular no sine+noise waveform is
generated and converted to mel):  spectral lines are placed on the FFT grid
that DiffSinger's own mel extractor uses and are then integrated with the same
librosa mel filter bank as ``modules/nsf_hifigan/nvSTFT.STFT``.

That guarantees the structured mel output is directly comparable to the mel
spectrograms DiffSinger is trained on (44.1 kHz / hop 512 / 2048 FFT / 128 bins /
40-16000 Hz, ``ln`` compression with ``clip_val=1e-5``).
"""

from __future__ import annotations

from typing import Optional

import librosa
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


def hann_window_sum(win_size: int) -> float:
    """Coherent gain of a periodic Hann window for a real sinusoid.

    ``torch.stft`` with ``win_length=W`` and a periodic Hann window maps a real
    sinusoid of amplitude ``A`` to a magnitude of ``A * sum(w) / 2``.  We use
    this factor to render spectral lines in "sine amplitude" units while the
    mel filter bank consumes STFT magnitudes.
    """
    window = torch.hann_window(win_size, periodic=True)
    return float(window.sum().item() / 2.0)


def noise_window_scale(win_size: int) -> float:
    """Expected STFT magnitude of white Gaussian noise per FFT bin.

    For white noise with unit variance the STFT coefficient is complex Gaussian
    with variance ``sum(w^2) / 2``; the expected magnitude equals its standard
    deviation, i.e. ``sqrt(sum(w^2) / 2)``.
    """
    window = torch.hann_window(win_size, periodic=True)
    return float(torch.sqrt((window ** 2).sum() / 2.0).item())


class MelProjection(nn.Module):
    """DiffSinger-compatible mel filter bank + spectral line renderer.

    Parameters mirror ``modules/nsf_hifigan/nvSTFT.STFT`` so the filter bank is
    bit-identical to the one used for binarization.

    Args:
        sample_rate: sampling rate (44100 for DiffSinger pc models).
        n_fft: FFT size (2048).
        win_size: STFT window size (2048).
        hop_size: frame hop (512), only used for the frame rate.
        n_mels: number of mel bins (128).
        fmin / fmax: mel range (40 / 16000).
        magnitude_scale: optional manual override of the sine amplitude to STFT
            magnitude factor (defaults to the analytic Hann coherent gain).
        noise_scale: optional manual override of the white noise STFT scale.
    """

    def __init__(
            self,
            sample_rate: int = 44100,
            n_fft: int = 2048,
            win_size: int = 2048,
            hop_size: int = 512,
            n_mels: int = 128,
            fmin: float = 40.0,
            fmax: float = 16000.0,
            magnitude_scale: Optional[float] = None,
            noise_scale: Optional[float] = None,
    ):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.n_fft = int(n_fft)
        self.win_size = int(win_size)
        self.hop_size = int(hop_size)
        self.n_mels = int(n_mels)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.frame_rate = self.sample_rate / self.hop_size

        mel_basis = librosa.filters.mel(
            sr=sample_rate, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax
        ).astype(np.float32)
        freqs = np.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1, dtype=np.float32)
        self.register_buffer('mel_basis', torch.from_numpy(mel_basis), persistent=False)
        self.register_buffer('freqs_hz', torch.from_numpy(freqs), persistent=False)
        self.register_buffer(
            'bin_positions', torch.linspace(0.0, n_fft / 2.0, n_fft // 2 + 1),
            persistent=False
        )

        self.magnitude_scale = float(
            hann_window_sum(win_size) if magnitude_scale is None else magnitude_scale
        )
        self.noise_scale = float(
            noise_window_scale(win_size) if noise_scale is None else noise_scale
        )

    # ------------------------------------------------------------------
    # properties
    # ------------------------------------------------------------------
    @property
    def n_freqs(self) -> int:
        return self.n_fft // 2 + 1

    @property
    def freq_resolution(self) -> float:
        return self.sample_rate / self.n_fft

    def mel_center_freqs(self) -> Tensor:
        """Approximate centre frequency of every mel filter (Hz)."""
        weights = self.mel_basis
        centers = (weights * self.freqs_hz.view(1, -1)).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-8)
        return centers

    # ------------------------------------------------------------------
    # spectral line rendering
    # ------------------------------------------------------------------
    def place_lines(
            self,
            line_freqs: Tensor,
            line_amps: Tensor,
            width_bins: float = 2.0,
            sine_units: bool = True,
    ) -> Tensor:
        """Render point spectral lines onto the FFT grid.

        Each line is spread over the neighbouring FFT bins with a Gaussian kernel
        whose FWHM equals ``width_bins`` (the Hann main lobe is ~4 bins wide for
        a 2048-point window, so the default of 2 bins is a conservative, slightly
        narrower approximation; the mel filter bank barely resolves the
        difference).

        Args:
            line_freqs: ``[B, T, N]`` line frequencies in Hz.
            line_amps: ``[B, T, N]`` line amplitudes (sine amplitude units by
                default, i.e. the amplitude of the equivalent real sinusoid).
            width_bins: kernel FWHM in FFT bins.
            sine_units: multiply by the analytic Hann coherent gain.

        Returns:
            ``[B, T, n_freqs]`` magnitude spectrum.
        """
        if line_freqs.shape != line_amps.shape:
            raise ValueError('line_freqs and line_amps must have the same shape')
        b, t, n = line_freqs.shape
        device = line_freqs.device
        amps = line_amps * (self.magnitude_scale if sine_units else 1.0)

        bin_pos = line_freqs / self.freq_resolution  # [B, T, N]
        center = torch.round(bin_pos)
        frac = bin_pos - center  # in (-0.5, 0.5]

        sigma = max(width_bins, 1e-3) / 2.3548200450309493  # FWHM -> sigma
        radius = max(1, int(np.ceil(2.0 * sigma)))
        offsets = torch.arange(-radius, radius + 1, device=device, dtype=bin_pos.dtype)

        out = torch.zeros(b, t, self.n_freqs, device=device, dtype=line_amps.dtype)
        for off in offsets:
            idx = (center + off).long().clamp(0, self.n_freqs - 1)
            delta = off.to(bin_pos.dtype) + frac  # exact distance in bins
            weight = torch.exp(-0.5 * (delta / sigma) ** 2)
            weight = weight * (line_freqs > 0).to(weight.dtype)
            out.scatter_add_(2, idx, amps * weight)
        return out

    def mel_from_spec(self, spec: Tensor) -> Tensor:
        """Integrate an FFT magnitude spectrum with the mel filter bank.

        Args:
            spec: ``[B, T, n_freqs]`` or ``[B, n_freqs, T]``.

        Returns:
            ``[B, T, n_mels]`` linear mel energies.
        """
        if spec.dim() != 3:
            raise ValueError('spec must be 3-dimensional')
        if spec.shape[-1] == self.n_freqs:
            spec_t = spec.transpose(1, 2)  # [B, F, T]
        elif spec.shape[1] == self.n_freqs:
            spec_t = spec
        else:
            raise ValueError(f'Unsupported spec shape {tuple(spec.shape)}')
        return torch.matmul(self.mel_basis, spec_t).transpose(1, 2)  # [B, T, M]

    def sample_envelope(self, envelope: Tensor, freqs: Tensor) -> Tensor:
        """Bilinearly sample a per-frame frequency envelope at arbitrary frequencies.

        Args:
            envelope: ``[B, T, n_freqs]`` envelope values (linear amplitude).
            freqs: ``[B, T, N]`` query frequencies in Hz.

        Returns:
            ``[B, T, N]`` sampled envelope values.
        """
        pos = (freqs / self.freq_resolution).clamp(0.0, self.n_freqs - 1.0)
        idx0 = torch.floor(pos).long()
        idx1 = (idx0 + 1).clamp(0, self.n_freqs - 1)
        frac = pos - idx0.to(pos.dtype)
        v0 = torch.gather(envelope, 2, idx0)
        v1 = torch.gather(envelope, 2, idx1)
        return v0 * (1.0 - frac) + v1 * frac

    def extra_repr(self) -> str:
        return (f'sr={self.sample_rate}, n_fft={self.n_fft}, n_mels={self.n_mels}, '
                f'fmin={self.fmin}, fmax={self.fmax}')
