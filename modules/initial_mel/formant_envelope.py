"""Formant envelope model.

The formant envelope is a *spectral weighting*: the predicted formants of the
current vowel are evaluated as resonances on the FFT grid and the resulting
envelope is applied **multiplicatively** to the harmonic amplitudes (and to the
noise branch).  Formant energy is never added independently, which is what makes
the harmonics survive the shallow diffusion instead of being replaced by an
independent additive formant layer.

The model is a small learnable module (suitable for "freeze the diffusion
backbone and only train this"):

* a per-vowel table of ``K`` formant centres ``F_k``, bandwidths ``BW_k`` and
  gains ``g_k``, initialized from Mandarin vowel formant priors;
* an optional lightweight temporal context network that predicts per-frame
  offsets of those parameters (co-articulation).

Only vowels own a table row; consonants share one neutral row so that the
envelope of consonants stays smooth and flat.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from modules.initial_mel.phoneme_types import VOWEL, PhonemeTypeTable

#: F1..F4 formant centres (Hz) of Mandarin vowels (adult female reference).
FORMANT_PRIORS_HZ: Dict[str, Tuple[float, ...]] = {
    'a': (850.0, 1220.0, 2810.0, 3500.0),
    'o': (500.0, 850.0, 2600.0, 3400.0),
    'e': (500.0, 1250.0, 2500.0, 3400.0),
    'E': (400.0, 2200.0, 2900.0, 3600.0),
    'i': (300.0, 2400.0, 3100.0, 3800.0),
    'i0': (350.0, 1450.0, 2500.0, 3500.0),
    'ir': (350.0, 1550.0, 2000.0, 3300.0),
    'u': (340.0, 760.0, 2400.0, 3400.0),
    'v': (300.0, 1950.0, 2600.0, 3500.0),
    'er': (500.0, 1350.0, 1750.0, 3400.0),
}
NEUTRAL_FORMANTS_HZ: Tuple[float, ...] = (500.0, 1500.0, 2500.0, 3500.0)
NEUTRAL_BANDWIDTHS_HZ: Tuple[float, ...] = (200.0, 260.0, 320.0, 400.0)
DEFAULT_BANDWIDTHS_HZ: Tuple[float, ...] = (80.0, 100.0, 140.0, 220.0)
DEFAULT_GAINS_DB: Tuple[float, ...] = (0.0, -4.0, -10.0, -16.0)


def vowel_prior_key(phone: str) -> Optional[str]:
    """Map a pinyin final to the closest simple-vowel prior."""
    name = phone.split('/', maxsplit=1)[1] if '/' in phone else phone
    if name in FORMANT_PRIORS_HZ:
        return name
    for ch in name:
        key = ch.lower()
        if key in ('a', 'o', 'e', 'i', 'u', 'v'):
            return key
    return None


class FormantEnvelopeModel(nn.Module):
    """Learnable multiplicative formant envelope.

    Args:
        cfg: the ``structured_mel_args['formant']`` mapping.
        phoneme_type_table: the ``PhonemeTypeTable`` (knows which token ids are vowels).
        sample_rate: audio sample rate.
        n_freqs: number of FFT bins.
        vowel_prior_overrides: optional ``phoneme name -> (F1..F4)`` overrides.
    """

    def __init__(
            self,
            cfg: dict,
            phoneme_type_table: PhonemeTypeTable,
            sample_rate: int = 44100,
            n_freqs: int = 1025,
            vowel_prior_overrides: Optional[Dict[str, Tuple[float, ...]]] = None,
    ):
        super().__init__()
        self.cfg = cfg
        self.num_formants = int(cfg.get('num_formants', 4))
        self.envelope_floor_db = float(cfg.get('envelope_floor_db', -42.0))
        self.normalize_envelope = bool(cfg.get('normalize_envelope', True))
        self.bandwidth_scale = float(cfg.get('bandwidth_scale', 1.0))
        self.resonator_sigma_oct = float(cfg.get('resonator_sigma_oct', 0.0))
        # High-frequency shelf of the vocal-tract envelope.  Gaussian resonators
        # decay far too fast above F4; the shelf keeps a realistic amount of high
        # frequency energy (which also prevents the "hollow / electronic"
        # character of an over-smoothed initial mel).
        self.hf_shelf_db = float(cfg.get('hf_shelf_db', -22.0))
        self.hf_shelf_start_hz = float(cfg.get('hf_shelf_start_hz', 4000.0))
        self.hf_shelf_tilt_db_per_oct = float(cfg.get('hf_shelf_tilt_db_per_oct', -1.0))
        self.tilt_db_per_oct = float(cfg.get('tilt_db_per_oct', 0.0))
        self.tilt_reference_hz = float(cfg.get('tilt_reference_hz', 1000.0))
        self.sample_rate = sample_rate
        self.n_freqs = n_freqs
        self.use_context_net = bool(cfg.get('use_context_net', True))

        vocab_size = phoneme_type_table.type_ids.shape[0]
        priors = dict(FORMANT_PRIORS_HZ)
        if vowel_prior_overrides:
            priors.update({k: tuple(v) for k, v in vowel_prior_overrides.items()})

        # Build one parameter row per vowel token, plus one shared neutral row.
        rows = []
        row_map = []
        neutral_row = None
        for token_id in range(vocab_size):
            is_vowel = bool(phoneme_type_table.is_vowel_id(token_id)) if token_id > 0 else False
            if is_vowel:
                phone = phoneme_type_table.phone_names[token_id - 1] if token_id > 0 else 'SP'
                key = vowel_prior_key(phone)
                if key is None:
                    centres = list(NEUTRAL_FORMANTS_HZ)
                    bws = list(NEUTRAL_BANDWIDTHS_HZ)
                    gains = [g - 8.0 for g in DEFAULT_GAINS_DB]
                else:
                    centres = list(priors[key])
                    bws = list(DEFAULT_BANDWIDTHS_HZ)
                    gains = list(DEFAULT_GAINS_DB)
                rows.append((phone, centres, bws, gains))
                row_map.append(len(rows) - 1)
            else:
                if neutral_row is None:
                    rows.append((
                        '<neutral>', list(NEUTRAL_FORMANTS_HZ),
                        list(NEUTRAL_BANDWIDTHS_HZ),
                        [g - 8.0 for g in DEFAULT_GAINS_DB],
                    ))
                    neutral_row = len(rows) - 1
                row_map.append(neutral_row)
        self.register_buffer('row_index', torch.tensor(row_map, dtype=torch.long), persistent=True)
        self.phone_rows = [r[0] for r in rows]

        n_rows = len(rows)
        centres = torch.tensor([r[1][:self.num_formants] for r in rows], dtype=torch.float32)
        bws = torch.tensor([r[2][:self.num_formants] for r in rows], dtype=torch.float32)
        gains = torch.tensor([r[3][:self.num_formants] for r in rows], dtype=torch.float32)
        self.log_f0 = nn.Parameter(torch.log(centres))
        self.log_bw = nn.Parameter(torch.log(bws))
        self.gain_db = nn.Parameter(gains)

        freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
        self.register_buffer('freqs_hz', freqs, persistent=False)

        if self.use_context_net:
            hidden = max(16, 3 * self.num_formants * 2)
            self.context_net = nn.Sequential(
                nn.Conv1d(3 * self.num_formants, hidden, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Conv1d(hidden, 3 * self.num_formants, kernel_size=5, padding=2),
            )
            nn.init.zeros_(self.context_net[-1].weight)
            nn.init.zeros_(self.context_net[-1].bias)

    # ------------------------------------------------------------------
    @property
    def n_rows(self) -> int:
        return self.log_f0.shape[0]

    def trainable_parameters(self):
        """Parameters that belong to the formant model (for freezing everything else)."""
        return list(self.parameters())

    def param_names(self) -> Tuple[str, ...]:
        return ('log_f0', 'log_bw', 'gain_db')

    def _prepare_params(self, token_ids: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """Gather per-frame formant parameters.

        Args:
            token_ids: ``[B, T]`` frame-level token ids (already expanded by mel2ph).

        Returns:
            ``centres_hz [B,T,K]``, ``bandwidths_hz [B,T,K]``, ``gains_db [B,T,K]``.
        """
        valid = (token_ids > 0) & (token_ids < self.row_index.shape[0])
        safe = token_ids.clamp(0, self.row_index.shape[0] - 1)
        rows = self.row_index[safe]
        log_f = self.log_f0[rows]
        log_bw = self.log_bw[rows]
        gain = self.gain_db[rows]
        if self.use_context_net:
            b, t, k = log_f.shape
            stacked = torch.cat([log_f, log_bw, gain], dim=-1).transpose(1, 2)  # [B, 3K, T]
            offsets = self.context_net(stacked).transpose(1, 2)  # [B, T, 3K]
            log_f = log_f + 0.1 * torch.tanh(offsets[..., :k])
            log_bw = log_bw + 0.1 * torch.tanh(offsets[..., k:2 * k])
            gain = gain + 2.0 * torch.tanh(offsets[..., 2 * k:])
        centres = torch.exp(log_f) * valid[..., None]
        bandwidths = torch.exp(log_bw).clamp(min=20.0) * self.bandwidth_scale * valid[..., None]
        gains = gain * valid[..., None]
        return centres, bandwidths, gains

    def envelope_db(self, token_ids: Tensor) -> Tensor:
        """Compute the envelope in dB on the FFT grid.

        Args:
            token_ids: ``[B, T]`` frame-level token ids.

        Returns:
            ``[B, T, n_freqs]`` envelope in dB, clamped to ``envelope_floor_db``
            (0 dB = the strongest formant peak after normalization).
        """
        centres, bandwidths, gains = self._prepare_params(token_ids)  # [B,T,K]
        freqs = self.freqs_hz.view(1, 1, 1, -1)  # [1, 1, 1, F]
        centres = centres.unsqueeze(-1)  # [B,T,K,1]
        bandwidths = bandwidths.unsqueeze(-1)
        if self.resonator_sigma_oct > 0:
            # Gaussian in log-frequency instead of Hz.
            log_ratio = torch.log2((freqs + 1e-6) / centres.clamp(min=1.0))
            sigma = torch.full_like(log_ratio, self.resonator_sigma_oct)
            gauss = torch.exp(-0.5 * (log_ratio / sigma) ** 2)
        else:
            gauss = torch.exp(-0.5 * ((freqs - centres) / bandwidths.clamp(min=20.0)) ** 2)
        power = (gauss ** 2) * torch.pow(10.0, gains.clamp(-60.0, 12.0) / 10.0).unsqueeze(-1)
        amplitude = torch.sqrt(power.sum(dim=2) + 1e-20)  # [B,T,F]
        env_db = 20.0 * torch.log10(amplitude + 1e-20)
        # Combine the formant resonances with a high frequency shelf so that the
        # vocal-tract envelope does not collapse above F4.
        freqs_1d = self.freqs_hz.clamp(min=1.0)
        shelf = self.hf_shelf_db + self.hf_shelf_tilt_db_per_oct * torch.log2(
            (freqs_1d / self.hf_shelf_start_hz).clamp(min=1.0)
        )
        shelf = torch.where(
            freqs_1d >= self.hf_shelf_start_hz,
            shelf,
            torch.full_like(shelf, -1e4),
        )
        if self.tilt_db_per_oct != 0.0:
            env_db = env_db + self.tilt_db_per_oct * torch.log2(
                freqs_1d / self.tilt_reference_hz
            ).view(1, 1, -1)
        env_db = torch.maximum(env_db, shelf.view(1, 1, -1))
        if self.normalize_envelope:
            env_db = env_db - env_db.amax(dim=-1, keepdim=True)
        return env_db.clamp(min=self.envelope_floor_db, max=0.0)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Return the multiplicative envelope as linear amplitude weights.

        Args:
            token_ids: ``[B, T]`` frame-level token ids.

        Returns:
            ``[B, T, n_freqs]`` linear amplitude weights, in ``(0, 1]``.
        """
        return torch.pow(10.0, self.envelope_db(token_ids) / 20.0)
