"""Noise branch: DiffSinger-compatible noise spectrum filler.

The noise branch produces the spectral part of unvoiced consonants, breath
(``AP``) and the low level silence floor.  It is generated *directly on the FFT
grid* with the same STFT scaling as DiffSinger's mel extractor, so that the
projection of the generated noise has the same statistics as the noise that a
matching STFT would produce for a real waveform.

Power consistency: for white Gaussian noise of RMS ``sigma`` the STFT magnitude
per bin is Rayleigh distributed with mean ``sigma * sqrt(sum(w^2)) * sqrt(pi/2)``
= ``sigma * noise_window_scale * 1.5708 / 2`` ... in practice we match
``E|X| = 1.2533 * sigma * noise_window_scale`` and divide it by ``E|N(0,1)| =
0.7979`` because the random field is a folded normal.  The ``1.5708`` factor in
``forward`` is exactly that ratio.

An optional spectral template (``noise.template``) can be computed from the
dataset by the preprocessing script: it is the average mel-domain noise shape of
DiffSinger's own harmonic/noise separation, which makes the filler "same source"
as DiffSinger's noise.  Without a template an analytic tilt is used.
"""

from __future__ import annotations

import pathlib
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from modules.initial_mel.mel_basis import MelProjection

#: E|N(0,1)| = sqrt(2/pi); E|X| / E|N| for the Rayleigh/RMS relation below
FOLDED_NORMAL_MEAN = float((2.0 / np.pi) ** 0.5)
RAYLEIGH_RMS_FACTOR = 1.2533141373155003  # E|X| / sigma for a complex Gaussian bin


class NoiseFiller(nn.Module):
    """Analytic + optionally data-template driven noise spectral filler.

    Args:
        cfg: the ``structured_mel_args['noise']`` mapping.
        mel_projection: the shared ``MelProjection`` instance.
    """

    def __init__(self, cfg: dict, mel_projection: MelProjection):
        super().__init__()
        self.cfg = cfg
        self.mel = mel_projection
        self.noise_level_db = float(cfg.get('noise_level_db', 0.0))
        self.tilt_db_per_oct = float(cfg.get('tilt_db_per_oct', 0.0))
        self.fricative_tilt_db_per_oct = float(cfg.get('fricative_tilt_db_per_oct', 5.0))
        self.silence_floor_db = float(cfg.get('silence_floor_db', -58.0))
        self.breathiness_gain = float(cfg.get('breathiness_gain', 0.6))
        self.smooth_bins = int(cfg.get('smooth_bins', 1))
        # Fricatives/aspiration have little low frequency energy; attenuate the
        # noise branch below ``low_cut_hz`` to avoid a broadband "hiss" that
        # fills the vowel valleys (a typical artificial-sounding artifact).
        self.low_cut_hz = float(cfg.get('low_cut_hz', 0.0))
        self.low_cut_db_per_oct = float(cfg.get('low_cut_db_per_oct', 24.0))
        self.gain_db = float(cfg.get('noise_gain_db', 0.0))
        self.power_consistent = bool(cfg.get('power_consistent', True))
        self.template_path = cfg.get('template')
        self.register_buffer('template_db', self._load_template(self.template_path), persistent=False)
        self.magnitude_per_sigma = (
            RAYLEIGH_RMS_FACTOR / FOLDED_NORMAL_MEAN if self.power_consistent else 1.0
        )

    def _load_template(self, path: Optional[str]) -> Tensor:
        if not path:
            return torch.zeros(self.mel.n_freqs)
        p = pathlib.Path(path)
        if not p.is_absolute():
            p = pathlib.Path.cwd() / p
        if not p.exists():
            print(f'| [noise_filler] template not found, falling back to analytic tilt: {p}')
            return torch.zeros(self.mel.n_freqs)
        arr = np.load(p).astype(np.float32)
        if arr.shape[0] != self.mel.n_freqs:
            raise ValueError(
                f'Noise template must have {self.mel.n_freqs} bins, got {arr.shape[0]}'
            )
        arr = arr - arr.max()
        return torch.from_numpy(np.clip(arr, -60.0, 0.0))

    def _random_field(self, shape, device, generator) -> Tensor:
        b, t, f = shape
        noise = torch.randn(shape, device=device, generator=generator)
        if self.smooth_bins > 1:
            k = self.smooth_bins if self.smooth_bins % 2 == 1 else self.smooth_bins + 1
            kernel = torch.ones(1, 1, k, device=device) / k
            noise = F.conv1d(
                noise.reshape(b * t, 1, f), kernel, padding=k // 2
            ).reshape(b, t, f)
        return noise

    def forward(
            self,
            n_frames: int,
            sigma: Tensor,
            tilt_db: Optional[Tensor] = None,
            generator: Optional[torch.Generator] = None,
    ) -> Tensor:
        """Render the noise branch into an FFT magnitude spectrum.

        Args:
            n_frames: number of frames ``T``.
            sigma: ``[B, T]`` noise RMS amplitude allocated to this frame.
            tilt_db: optional ``[B, T]`` extra spectral tilt in dB/octave
                (e.g. more high frequency energy for fricatives).
            generator: explicit ``torch.Generator``.

        Returns:
            ``[B, T, n_freqs]`` magnitude spectrum of the noise branch.
        """
        b, t = sigma.shape
        if t != n_frames:
            raise ValueError(f'noise branch got {t} frames, expected {n_frames}')
        device = sigma.device
        if generator is None:
            generator = torch.Generator(device=device)
            generator.manual_seed(0)
        noise = self._random_field((b, t, self.mel.n_freqs), device, generator).abs()

        # 1000 Hz is the spectral tilt pivot
        log2_freq = torch.log2((self.mel.freqs_hz.clamp(min=1.0)) / 1000.0)
        base_tilt = self.tilt_db_per_oct + (tilt_db if tilt_db is not None else 0.0)
        if not torch.is_tensor(base_tilt):
            base_tilt = torch.tensor(float(base_tilt), device=device)
        if base_tilt.dim() == 2:
            base_tilt = base_tilt.unsqueeze(-1)
        spectral_weight = torch.pow(10.0, (base_tilt * log2_freq.view(1, 1, -1)) / 20.0)
        if self.low_cut_hz > 0:
            freqs = self.mel.freqs_hz.clamp(min=1.0)
            low_cut_db = -self.low_cut_db_per_oct * torch.log2(
                (self.low_cut_hz / freqs).clamp(min=1.0)
            )
            spectral_weight = spectral_weight * torch.pow(
                10.0, low_cut_db.view(1, 1, -1) / 20.0
            )
        if self.template_db.abs().sum() > 0:
            spectral_weight = spectral_weight * torch.pow(
                10.0, self.template_db.view(1, 1, -1) / 20.0
            )
        level = (
            self.magnitude_per_sigma
            * self.mel.noise_scale
            * (10.0 ** (self.noise_level_db / 20.0))
            * (10.0 ** (self.gain_db / 20.0))
        )
        spec = noise * spectral_weight * level
        return spec * sigma.unsqueeze(-1)
