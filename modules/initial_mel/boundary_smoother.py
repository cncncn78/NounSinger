"""Boundary smoothing: soft masks and energy continuity across phoneme boundaries.

Vowels / consonants / silences are *not* hard-cut per frame.  The builder turns
the per-phoneme type weights into frame-level masks and then cross-fades them
over 2-4 frames at every boundary (a normalized Hann kernel).  The energy
envelope is smoothed by the same mechanism, and a final step-wise limiter
guarantees that the log-mel energy never jumps faster than a configurable
number of dB per frame.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


def make_hann_kernel(width: int, device=None, dtype=torch.float32) -> Tensor:
    """Normalized symmetric Hann smoothing kernel of the requested width.

    ``width`` is forced to be odd so that the kernel has a center tap; the
    classical ``0.5 * (1 - cos(2 pi i / (N + 1)))`` taper is used (a periodic
    Hann window of odd length degenerates to ``[0, 1, 0]``, which would not
    smooth at all).
    """
    width = max(1, int(width))
    if width == 1:
        return torch.ones(1, 1, 1, device=device, dtype=dtype)
    if width % 2 == 0:
        width += 1
    i = torch.arange(1, width + 1, device=device, dtype=dtype)
    kernel = 0.5 - 0.5 * torch.cos(2.0 * torch.pi * i / (width + 1))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, width)


class BoundarySmoother:
    """Soft-mask construction and log-domain energy continuity helpers.

    Args:
        cfg: the ``structured_mel_args['boundary']`` mapping.
        device: optional torch device.
    """

    def __init__(self, cfg: dict, device=None):
        self.cfg = cfg
        self.transition_frames = int(cfg.get('transition_frames', 3))
        self.max_transition_frames = int(cfg.get('max_transition_frames', 4))
        self.max_log_energy_step_db = float(cfg.get('max_log_energy_step_db', 2.5))
        self.padding_log_mel = float(cfg.get('padding_log_mel', -11.5))
        if not 2 <= self.transition_frames <= self.max_transition_frames:
            raise ValueError(
                f'transition_frames must be within [2, {self.max_transition_frames}], '
                f'got {self.transition_frames}'
            )
        self.device = device

    # ------------------------------------------------------------------
    def frames_to_phonemes(self, mel2ph: Tensor, ph_values: Tensor) -> Tensor:
        """Expand phoneme-level values ``[B, N_ph, ...]`` to frame level ``[B, T, ...]``.

        .. note::
           ``mel2ph`` may contain token ids (DiffSinger convention) rather than
           phoneme positions; in that case pass a *token id* indexed table.
        """
        if mel2ph.dim() != 2:
            raise ValueError('mel2ph must be [B, T]')
        b, t = mel2ph.shape
        n_ph = ph_values.shape[1]
        safe = mel2ph.clamp(0, n_ph - 1)
        gather_index = safe.unsqueeze(-1).expand(-1, -1, *ph_values.shape[2:])
        return torch.gather(ph_values, 1, gather_index)

    def smooth_frames(self, x: Tensor, width: Optional[int] = None) -> Tensor:
        """Temporally smooth ``[B, T, C]`` features with a normalized Hann kernel."""
        width = self.transition_frames if width is None else width
        kernel = make_hann_kernel(width, device=x.device, dtype=x.dtype)
        pad = kernel.shape[-1] // 2
        x_t = x.transpose(1, 2)  # [B, C, T]
        x_t = F.pad(x_t, (pad, pad), mode='replicate')
        out = F.conv1d(x_t, kernel.expand(x_t.shape[1], 1, -1), groups=x_t.shape[1])
        return out.transpose(1, 2)

    def smooth_soft_masks(self, frame_masks: Tensor, valid: Optional[Tensor] = None) -> Tensor:
        """Cross-fade frame-level soft masks over 2-4 frames.

        Args:
            frame_masks: ``[B, T, K]`` per-frame construction masks.
            valid: optional ``[B, T]`` boolean of valid frames.

        Returns:
            ``[B, T, K]`` smoothed masks (zero on padding frames).
        """
        masks = frame_masks
        if valid is not None:
            masks = masks * valid.unsqueeze(-1).to(masks.dtype)
        if self.transition_frames > 1:
            masks = self.smooth_frames(masks)
        masks = masks.clamp(min=0.0, max=1.0)
        if valid is not None:
            masks = masks * valid.unsqueeze(-1).to(masks.dtype)
        return masks

    def smooth_energy(self, energy: Tensor, valid: Optional[Tensor] = None) -> Tensor:
        """Smooth a ``[B, T]`` energy curve in the log (dB) domain.

        Masked frames are zeroed *before* the convolution (and re-zeroed after it)
        with ``torch.where`` instead of a multiplication, so that non-finite input
        values (e.g. ``-inf`` energy of digital silence) can never produce
        ``0 * inf = nan`` from the cross-fade of padding frames.
        """
        if valid is not None:
            energy = torch.where(valid, energy, torch.zeros_like(energy))
        energy = self.smooth_frames(energy.unsqueeze(-1)).squeeze(-1)
        if valid is not None:
            energy = torch.where(valid, energy, torch.zeros_like(energy))
        return energy

    def limit_log_energy(self, log_energy: Tensor, valid: Optional[Tensor] = None) -> Tensor:
        """Limit the frame-to-frame step of a log-energy curve (dB).

        The cumulative-sum formulation keeps the curve continuous: the returned
        curve never changes by more than ``max_log_energy_step_db`` per frame.
        """
        b, t = log_energy.shape
        if t <= 1:
            return log_energy
        diff = log_energy[:, 1:] - log_energy[:, :-1]
        if valid is not None:
            diff = diff * (valid[:, 1:] & valid[:, :-1]).to(diff.dtype)
        clipped = diff.clamp(-self.max_log_energy_step_db, self.max_log_energy_step_db)
        out = torch.cat([
            log_energy[:, :1],
            log_energy[:, :1] + torch.cumsum(clipped, dim=1)
        ], dim=1)
        if valid is not None:
            out = out * valid.to(out.dtype) + self.padding_log_mel * (~valid).to(out.dtype)
        return out

    def blend_silence(self, mel: Tensor, silence_mask: Tensor) -> Tensor:
        """Blend a flat silence floor into the log-mel spectrogram.

        Args:
            mel: ``[B, T, M]`` log-mel.
            silence_mask: ``[B, T, 1]`` or ``[B, T]`` silence weight in ``[0, 1]``.

        Returns:
            ``[B, T, M]`` blended log-mel.
        """
        if silence_mask.dim() == 2:
            silence_mask = silence_mask.unsqueeze(-1)
        return mel * (1.0 - silence_mask) + self.padding_log_mel * silence_mask
