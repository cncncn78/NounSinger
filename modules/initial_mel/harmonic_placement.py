"""Harmonic (vowel) branch: physically structured harmonic line placement.

For every voiced frame the harmonics ``f_n = n * F0`` are rendered as spectral
lines on DiffSinger's FFT grid and integrated with the mel filter bank.  This
reproduces, in the mel domain, what a sinusoidal harmonic stack would look like
after a 2048-point Hann STFT + mel projection, without ever synthesizing a
waveform.

The amplitude of the ``n``-th harmonic is

    A_n(t) = amp_h(t) * sqrt(2) * w_n(t) / ||w(t)||,
    w_n(t) = rolloff(n) * envelope(f_n, t)

where
* ``amp_h(t)`` is the RMS amplitude allocated to the harmonic branch.  It is
  derived from the (predicted) energy curve and the harmonic/noise power shares
  of the frame, so the *reconstructed total power* matches the energy curve
  instead of relying on an empirical gain calibration,
* ``envelope(f, t)`` is the **multiplicatively applied** formant envelope,
* ``rolloff(n) = 10 ** (rolloff_db_per_oct * log2(n) / 20)`` is the configurable
  spectral slope of the glottal source.

For a real sinusoid of amplitude ``A`` a Hann-window STFT yields a magnitude of
``A * sum(w) / 2`` (see ``mel_basis.hann_window_sum``), which is exactly the
scaling used by ``MelProjection.place_lines``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from modules.initial_mel.mel_basis import MelProjection


class HarmonicPlacer(nn.Module):
    """Places F0 harmonics on the FFT grid with formant weighting.

    Args:
        cfg: the ``structured_mel_args['harmonic']`` mapping.
        mel_projection: the shared ``MelProjection`` instance.
    """

    def __init__(self, cfg: dict, mel_projection: MelProjection):
        super().__init__()
        self.cfg = cfg
        self.mel = mel_projection
        self.num_harmonics = int(cfg.get('num_harmonics', 120))
        self.rolloff_db_per_oct = float(cfg.get('rolloff_db_per_oct', -6.0))
        self.reference_harmonic = int(cfg.get('reference_harmonic', 1))
        self.line_width_bins = float(cfg.get('line_width_bins', 2.0))
        self.nyquist_margin = float(cfg.get('nyquist_margin', 0.95))
        self.harmonic_floor_db = float(cfg.get('harmonic_floor_db', -60.0))
        self.gain_db = float(cfg.get('harmonic_gain_db', 0.0))
        self.normalize_power = bool(cfg.get('normalize_power', True))

    def harmonic_amplitudes(self, f0: Tensor) -> Tuple[Tensor, Tensor]:
        """Build harmonic frequencies and source rolloff amplitudes.

        Args:
            f0: ``[B, T]`` F0 curve in Hz (0 = unvoiced).

        Returns:
            harmonic_freqs ``[B, T, N]`` (Hz) and rolloff_amps ``[B, T, N]``.
        """
        b, t = f0.shape
        n = torch.arange(
            1, self.num_harmonics + 1, device=f0.device, dtype=f0.dtype
        ).view(1, 1, -1)  # [1, 1, N]
        freqs = n * f0.unsqueeze(-1)  # [B, T, N]
        rolloff = torch.pow(
            torch.tensor(10.0, device=f0.device, dtype=f0.dtype),
            self.rolloff_db_per_oct * torch.log2(n.clamp(min=1)) / 20.0,
        )  # [1, 1, N]
        nyquist = self.mel.sample_rate / 2.0 * self.nyquist_margin
        valid = (f0.unsqueeze(-1) > 0) & (freqs <= nyquist)
        freqs = freqs * valid.to(freqs.dtype)
        rolloff = rolloff * valid.to(rolloff.dtype)
        return freqs, rolloff

    def forward(
            self,
            f0: Tensor,
            amplitude: Tensor,
            envelope: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Render the harmonic branch into an FFT magnitude spectrum.

        Args:
            f0: ``[B, T]`` F0 curve in Hz.
            amplitude: ``[B, T]`` RMS amplitude allocated to the harmonic branch.
            envelope: ``[B, T, n_freqs]`` multiplicative formant envelope.

        Returns:
            ``(spec [B, T, n_freqs], harmonic_freqs [B, T, N], harmonic_amps [B, T, N])``.
        """
        freqs, rolloff = self.harmonic_amplitudes(f0)  # [B,T,N]
        env_at_harmonics = self.mel.sample_envelope(envelope, freqs)  # [B,T,N]
        weights = rolloff * env_at_harmonics
        if self.normalize_power:
            # IMPORTANT: clamp *inside* the sqrt. Clamping the sqrt's output would
            # let d(sqrt)/dx = inf be multiplied by a zero clamp gradient, which
            # yields NaN gradients for silent/padding frames (||w|| == 0).
            weight_sq = torch.clamp((weights ** 2).sum(dim=-1, keepdim=True), min=1e-16)
            weight_norm = torch.sqrt(weight_sq)
            amps = (amplitude.unsqueeze(-1) * (2.0 ** 0.5)) * weights / weight_norm
        else:
            amps = amplitude.unsqueeze(-1) * weights
        amps = amps * (10.0 ** (self.gain_db / 20.0))
        # Drop negligible harmonics relative to the strongest one in each frame.
        scale = amps.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        floor = scale * (10.0 ** (self.harmonic_floor_db / 20.0))
        amps = torch.where(amps.abs() >= floor, amps, torch.zeros_like(amps))
        spec = self.mel.place_lines(freqs, amps, width_bins=self.line_width_bins)
        return spec, freqs, amps
