"""StructuredMelBuilder: physically structured mel-spectrogram construction.

This module replaces the *initial mel source* of DiffSinger's shallow diffusion
with a physically structured spectrogram built **directly in the mel domain**:

  per-frame F0 (with natural jitter) -> harmonic line placement on the FFT grid
  -> multiplicative formant envelope -> mel filter bank integration
  + phoneme-type shaped noise branch
  + 2-4 frame soft boundary cross-fade and a log-energy continuity limiter.

Nothing here synthesizes a waveform; the only "signal model" is a spectral line
and noise power model evaluated in the STFT/mel domain.

Expected inputs are exactly the tensors available inside
``DiffSingerAcoustic.forward``:

* ``txt_tokens``  ``[B, N_ph]`` token ids (0 = padding),
* ``mel2ph``      ``[B, T]`` frame -> token id map (0 = padding frame),
* ``f0``          ``[B, T]`` final F0 curve in Hz (MIDI note + predicted delta
  pitch, including vibrato/jitter — the builder never smooths it),
* ``energy``      optional ``[B, T]`` energy curve in dB (DiffSinger variance),
* ``voicing`` / ``breathiness`` optional variance curves in dB,
* ``base_pitch``  optional ``[B, T]`` music-score F0 in Hz (only used for the
  reported delta-pitch diagnostics; ``f0 - base_pitch`` is the pitch model output).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from modules.initial_mel.boundary_smoother import BoundarySmoother, make_hann_kernel
from modules.initial_mel.config import ENERGY_PRIOR_DB, StructuredMelConfig
from modules.initial_mel.formant_envelope import FormantEnvelopeModel
from modules.initial_mel.harmonic_placement import HarmonicPlacer
from modules.initial_mel.mel_basis import MelProjection
from modules.initial_mel.noise_filler import NoiseFiller
from modules.initial_mel.phoneme_types import (
    BREATH, MASK_NAMES, PHONEME_TYPE_NAMES, SILENCE, UNVOICED_OBSTRUENT, VOWEL,
    PhonemeTypeTable,
)

MASK_INDEX = {name: i for i, name in enumerate(MASK_NAMES)}


class StructuredMelBuilder(nn.Module):
    """Build a structured log-mel spectrogram as the shallow diffusion source.

    Args:
        phoneme_dictionary: a ``utils.phoneme_utils.PhonemeDictionary`` instance.
        out_dims: number of mel bins (128 for DiffSinger pc models).
        sample_rate / hop_size / n_fft / win_size / n_mels / fmin / fmax: mel
            extraction parameters, which must match the acoustic model config.
        structured_mel_args: the ``structured_mel_args`` mapping from YAML.
    """

    def __init__(
            self,
            phoneme_dictionary,
            out_dims: int = 128,
            sample_rate: int = 44100,
            hop_size: int = 512,
            n_fft: int = 2048,
            win_size: int = 2048,
            n_mels: int = 128,
            fmin: float = 40.0,
            fmax: float = 16000.0,
            structured_mel_args: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.cfg = StructuredMelConfig(structured_mel_args)
        self.out_dims = int(out_dims)
        self.sample_rate = int(sample_rate)
        self.hop_size = int(hop_size)
        self.frame_rate = self.sample_rate / self.hop_size

        self.mel = MelProjection(
            sample_rate=sample_rate, n_fft=n_fft, win_size=win_size, hop_size=hop_size,
            n_mels=n_mels, fmin=fmin, fmax=fmax
        )
        type_cfg = self.cfg.section('phoneme_types')
        self.type_table = PhonemeTypeTable(
            phoneme_dictionary,
            type_weights=type_cfg.get('type_weights'),
            default=type_cfg.get('default', VOWEL),
            overrides=type_cfg.get('overrides'),
        )
        self.formant = FormantEnvelopeModel(
            cfg=self.cfg.section('formant'),
            phoneme_type_table=self.type_table,
            sample_rate=sample_rate,
            n_freqs=self.mel.n_freqs,
            vowel_prior_overrides=self.cfg.get('formant.priors'),
        )
        self.harmonic = HarmonicPlacer(self.cfg.section('harmonic'), self.mel)
        self.noise = NoiseFiller(self.cfg.section('noise'), self.mel)
        self.smoother = BoundarySmoother(self.cfg.section('boundary'))

        # per-token loudness prior (absolute RMS dB) used when no energy is given
        prior = torch.zeros(self.type_table.mask_table.shape[0], dtype=torch.float32)
        for token_id in range(prior.shape[0]):
            type_name = PHONEME_TYPE_NAMES[int(self.type_table.type_ids[token_id])]
            prior[token_id] = float(ENERGY_PRIOR_DB.get(type_name, -20.0))
        self.register_buffer('energy_prior_db', prior, persistent=False)

        # frame level "fricative-ness": unvoiced obstruents get an extra HF tilt
        fricative = torch.zeros_like(prior)
        for token_id in range(prior.shape[0]):
            type_name = PHONEME_TYPE_NAMES[int(self.type_table.type_ids[token_id])]
            fricative[token_id] = 1.0 if type_name == UNVOICED_OBSTRUENT else 0.0
        self.register_buffer('fricative_weight', fricative, persistent=False)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _generator(self, device, seed: Optional[int] = None) -> torch.Generator:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(self.cfg.seed if seed is None else seed))
        return gen

    def _expand_frames(self, mel2ph: Tensor, table: Tensor) -> Tensor:
        """Gather a token-id indexed table to frame level."""
        n = table.shape[0]
        safe = mel2ph.clamp(0, n - 1)
        return table[safe]

    @staticmethod
    def _frames_to_token_ids(mel2ph: Tensor, txt_tokens: Tensor) -> Tensor:
        """Map frame-to-phoneme *positions* to vocabulary token ids.

        DiffSinger's ``mel2ph`` contains 1-based phoneme positions
        (``0`` = padding) while ``txt_tokens`` contains the vocabulary ids of the
        same phonemes.  The builder needs token ids to look up phoneme types,
        formant tables and loudness priors.
        """
        b, t = mel2ph.shape
        n_ph = txt_tokens.shape[1]
        index = (mel2ph - 1).clamp(min=0, max=max(n_ph - 1, 0)).long()
        token_ids = torch.gather(
            txt_tokens, 1, index.clamp(max=max(txt_tokens.shape[1] - 1, 0))
        )
        return torch.where(mel2ph > 0, token_ids, torch.zeros_like(token_ids))

    def _jitter_f0(self, f0: Tensor, generator: torch.Generator) -> Tensor:
        """Add a band-limited micro jitter on top of the (already jittered) F0."""
        f0_cfg = self.cfg.section('f0')
        jitter_cents = float(f0_cfg.get('jitter_cents', 0.0))
        if jitter_cents <= 0:
            return f0
        max_cents = float(f0_cfg.get('jitter_max_cents', 30.0))
        rate = max(0.5, float(f0_cfg.get('jitter_rate_hz', 5.5)))

        b, t = f0.shape
        device = f0.device
        white = torch.randn(b, t, device=device, generator=generator)
        width = max(3, int(round(self.frame_rate / rate)))
        if width % 2 == 0:
            width += 1
        kernel = make_hann_kernel(width, device=device, dtype=white.dtype).view(1, 1, -1)
        pad = width // 2
        filtered = F.conv1d(F.pad(white.unsqueeze(1), (pad, pad), mode='replicate'), kernel).squeeze(1)
        filtered = filtered / (filtered.std(dim=1, keepdim=True) + 1e-6)
        cents = (filtered * jitter_cents).clamp(-max_cents, max_cents)
        f0_jittered = f0 * torch.pow(torch.tensor(2.0, device=device), cents / 1200.0)

        f0_cfg_min = float(f0_cfg.get('min_hz', 60.0))
        f0_cfg_max = float(f0_cfg.get('max_hz', 1600.0))
        voiced = f0 > float(f0_cfg.get('voiced_threshold_hz', 30.0))
        f0_jittered = f0_jittered.clamp(f0_cfg_min, f0_cfg_max)
        return torch.where(voiced, f0_jittered, f0)

    def _loudness(
            self,
            frame_token_ids: Tensor,
            energy: Optional[Tensor],
            valid: Tensor,
    ) -> Tensor:
        """Per-frame linear loudness (dimensionless amplitude).

        * ``energy.source == 'variance'`` and an energy curve is available: the dB
          energy curve is used directly as loudness (DiffSinger's energy is the
          waveform RMS in dB, so ``10 ** (energy / 20)`` is an amplitude).
        * otherwise: a smooth phoneme-type prior in the same absolute dB space.
        """
        energy_cfg = self.cfg.section('energy')
        source = energy_cfg.get('source', 'variance')
        floor_db = float(energy_cfg.get('floor_db', -55.0))
        if source == 'variance' and energy is not None:
            # Digital silence can have -inf energy (librosa log of rms == 0);
            # sanitize before any smoothing so the builder stays finite.
            log_loudness = torch.nan_to_num(
                energy, nan=floor_db, posinf=floor_db, neginf=floor_db
            )
        else:
            log_loudness = self._expand_frames(frame_token_ids, self.energy_prior_db)
        # The loudness envelope is smoothed slightly wider than the phoneme masks
        # so that vowel/consonant level differences are cross-faded too (this also
        # keeps the resulting frame energy continuous across boundaries).
        smooth_frames = int(energy_cfg.get('smooth_frames', self.smoother.transition_frames))
        log_loudness = self.smoother.smooth_energy(log_loudness, valid)
        if smooth_frames and smooth_frames > 1:
            log_loudness = self.smoother.smooth_frames(
                log_loudness.unsqueeze(-1), width=smooth_frames
            ).squeeze(-1)
            if valid is not None:
                log_loudness = log_loudness * valid.to(log_loudness.dtype)
        log_loudness = log_loudness + float(energy_cfg.get('offset_db', 0.0))
        log_loudness = log_loudness.clamp(min=floor_db, max=6.0)
        return torch.pow(torch.tensor(10.0, device=log_loudness.device), log_loudness / 20.0)

    def _voicing_modulation(self, loudness: Tensor, voicing: Optional[Tensor]) -> Tensor:
        gain = float(self.cfg.get('energy.voicing_gain', 0.0))
        if voicing is None or gain <= 0:
            return loudness
        voicing_linear = torch.pow(torch.tensor(10.0, device=voicing.device), voicing / 20.0)
        voicing_linear = voicing_linear / voicing_linear.amax(dim=1, keepdim=True).clamp(min=1e-6)
        return loudness * ((1.0 - gain) + gain * voicing_linear)

    # ------------------------------------------------------------------
    def forward(
            self,
            txt_tokens: Tensor,
            mel2ph: Tensor,
            f0: Tensor,
            energy: Optional[Tensor] = None,
            voicing: Optional[Tensor] = None,
            breathiness: Optional[Tensor] = None,
            base_pitch: Optional[Tensor] = None,
            seed: Optional[int] = None,
            return_diagnostics: bool = True,
    ) -> Dict[str, Tensor]:
        """Construct the structured log-mel spectrogram.

        Returns:
            A dict with at least ``mel`` ``[B, T, M]`` (log-e mel, DiffSinger
            convention) plus optional diagnostics.
        """
        if mel2ph.dim() != 2:
            raise ValueError('mel2ph must be [B, T]')
        if f0.shape != mel2ph.shape:
            raise ValueError(f'f0 shape {tuple(f0.shape)} != mel2ph shape {tuple(mel2ph.shape)}')
        if txt_tokens.dim() != 2:
            raise ValueError('txt_tokens must be [B, N_ph]')

        b, t = mel2ph.shape
        device = mel2ph.device
        valid = mel2ph > 0
        generator = self._generator(device, seed=seed)

        # DiffSinger convention: mel2ph holds *phoneme positions* (1..N_ph,
        # 0 = padding), while txt_tokens holds vocabulary token ids.  Map frame
        # positions to token ids so that phoneme types / formant tables are
        # looked up with the correct token id.
        frame_token_ids = self._frames_to_token_ids(mel2ph, txt_tokens)  # [B, T]

        # 1) phoneme types -> frame soft masks (2-4 frame cross-fade)
        frame_masks_raw = self._expand_frames(frame_token_ids, self.type_table.mask_table)  # [B,T,K]
        frame_masks = self.smoother.smooth_soft_masks(frame_masks_raw, valid)
        harmonic_mask = frame_masks[..., MASK_INDEX['harmonic']]
        noise_mask = frame_masks[..., MASK_INDEX['noise']]
        silence_mask = frame_masks[..., MASK_INDEX['silence']]

        # 2) F0 (jittered, never smoothed) and its multiplicative formant envelope
        f0_jittered = self._jitter_f0(f0, generator)
        envelope = self.formant(frame_token_ids)               # [B, T, n_freqs] linear
        envelope_db = self.formant.envelope_db(frame_token_ids)

        # 3) loudness envelope (energy curve / type prior) as RMS amplitude
        rms = self._loudness(frame_token_ids, energy, valid)
        denom = (harmonic_mask + noise_mask).clamp(min=1e-6)
        harmonic_share = harmonic_mask / denom
        noise_share = noise_mask / denom
        # sqrt with the epsilon *inside* to keep the gradient finite at share == 0
        harmonic_amp = rms * torch.sqrt(harmonic_share.clamp(0.0, 1.0) + 1e-12)
        noise_amp = rms * torch.sqrt(noise_share.clamp(0.0, 1.0) + 1e-12)
        harmonic_amp = self._voicing_modulation(harmonic_amp, voicing)

        # 4) harmonic branch (vowels and voiced phones)
        harmonic_spec, harmonic_freqs, harmonic_amps = self.harmonic(
            f0_jittered, harmonic_amp, envelope
        )

        # 5) noise branch (consonants / breath / silence floor)
        fricative = self._expand_frames(frame_token_ids, self.fricative_weight)
        tilt = fricative * float(self.cfg.get('noise.fricative_tilt_db_per_oct', 0.0))
        if breathiness is not None:
            breath = torch.pow(torch.tensor(10.0, device=device), breathiness / 20.0)
            breath = breath / breath.amax(dim=1, keepdim=True).clamp(min=1e-6)
            noise_amp = noise_amp * (
                1.0 + float(self.cfg.get('noise.breathiness_gain', 0.0)) * breath
            )
        noise_spec = self.noise(t, noise_amp, tilt_db=tilt, generator=generator)

        # 6) mel filter bank integration and log compression
        spec = harmonic_spec + noise_spec                       # [B, T, n_freqs]
        mel_energy = self.mel.mel_from_spec(spec)               # [B, T, M] linear
        output_gain = 10.0 ** (float(self.cfg.get('postprocess.output_gain_db', 0.0)) / 20.0)
        mel_energy = mel_energy * output_gain
        log_floor = float(self.cfg.get('mel.log_floor', -11.5))
        mel = torch.log(mel_energy.clamp(min=math.exp(log_floor)))

        # 7) silence floor + padding mask + edge fade + clamp
        mel = self.smoother.blend_silence(mel, silence_mask)
        mel = self._apply_edges(mel, valid)
        vmin = float(self.cfg.get('mel.vmin', -12.0))
        vmax = float(self.cfg.get('mel.vmax', 0.0))
        mel = mel.clamp(vmin, vmax)
        padding_value = float(self.cfg.get('boundary.padding_log_mel', log_floor))
        mel = torch.nan_to_num(mel, nan=padding_value, posinf=vmax, neginf=vmin)
        mel = torch.where(valid.unsqueeze(-1), mel, torch.full_like(mel, padding_value))

        out: Dict[str, Tensor] = {'mel': mel}
        if return_diagnostics:
            delta_pitch = None
            if base_pitch is not None:
                delta_pitch = 12.0 * torch.log2(
                    f0.clamp(min=1.0) / base_pitch.clamp(min=1.0)
                )
            out.update({
                'f0': f0_jittered,
                'harmonic_spec': harmonic_spec,
                'noise_spec': noise_spec,
                'harmonic_freqs': harmonic_freqs,
                'harmonic_amps': harmonic_amps,
                'envelope_db': envelope_db,
                'rms': rms,
                'frame_masks': frame_masks,
                'harmonic_mask': harmonic_mask,
                'noise_mask': noise_mask,
                'silence_mask': silence_mask,
                'delta_pitch': delta_pitch,
            })
        return out

    def _apply_edges(self, mel: Tensor, valid: Tensor) -> Tensor:
        """Fade the first/last valid frames towards the padding level."""
        fade = int(self.cfg.get('postprocess.edge_fade_frames', 0))
        if fade <= 0:
            return mel
        b, t, m = mel.shape
        padding = float(self.cfg.get('boundary.padding_log_mel', -11.5))
        device = mel.device
        dtype = mel.dtype
        idx = torch.arange(t, device=device, dtype=dtype).view(1, -1)
        lengths = valid.long().sum(dim=1).to(dtype).unsqueeze(1)
        head_w = (idx / fade).clamp(0.0, 1.0)
        tail_w = ((lengths - 1.0 - idx) / fade).clamp(0.0, 1.0)
        w = torch.minimum(head_w, tail_w) * valid.to(dtype)
        return mel * w.unsqueeze(-1) + padding * (1.0 - w).unsqueeze(-1)

    # ------------------------------------------------------------------
    def trainable_parameters(self):
        """Parameters that may be trained while the diffusion backbone is frozen."""
        return list(self.formant.parameters())

    def trainable_parameter_names(self):
        return [f'structured_mel_builder.{name}' for name, _ in self.formant.named_parameters()]

