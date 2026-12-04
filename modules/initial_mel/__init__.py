"""Independent initial-mel source for DiffSinger shallow diffusion.

The package implements *physically structured* mel-spectrogram construction so
that the shallow diffusion source of DiffSinger can be produced analytically
instead of by the learned auxiliary mel decoder:

    txt_tokens / mel2ph / f0 / energy
        -> phoneme type soft masks (vowel / consonant / silence)
        -> harmonic line placement on the FFT grid (n * F0)
        -> multiplicative formant envelope (per-vowel formant model)
        -> noise filler (consonants, breath, silence floor)
        -> 2-4 frame boundary cross-fade + log-energy continuity limiter
        -> DiffSinger-compatible log-mel spectrogram [B, T, 128]

Nothing is synthesized in the waveform domain: all construction happens on the
FFT/mel grid used by DiffSinger's own mel extractor.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from modules.initial_mel.boundary_smoother import BoundarySmoother, make_hann_kernel
from modules.initial_mel.builder import StructuredMelBuilder
from modules.initial_mel.config import (
    DEFAULT_STRUCTURED_MEL_ARGS, StructuredMelConfig, deep_merge,
)
from modules.initial_mel.formant_envelope import FormantEnvelopeModel
from modules.initial_mel.harmonic_placement import HarmonicPlacer
from modules.initial_mel.mel_basis import MelProjection, hann_window_sum, noise_window_scale
from modules.initial_mel.noise_filler import NoiseFiller
from modules.initial_mel.phoneme_types import (
    DEFAULT_PHONEME_TYPES, DEFAULT_TYPE_WEIGHTS, MASK_NAMES, PHONEME_TYPE_NAMES,
    PhonemeTypeTable, classify_phone,
)

__all__ = [
    'StructuredMelBuilder',
    'StructuredMelConfig',
    'DEFAULT_STRUCTURED_MEL_ARGS',
    'deep_merge',
    'MelProjection',
    'HarmonicPlacer',
    'FormantEnvelopeModel',
    'NoiseFiller',
    'BoundarySmoother',
    'PhonemeTypeTable',
    'classify_phone',
    'MASK_NAMES',
    'PHONEME_TYPE_NAMES',
    'DEFAULT_PHONEME_TYPES',
    'DEFAULT_TYPE_WEIGHTS',
    'build_structured_mel_builder',
]


def build_structured_mel_builder(
        phoneme_dictionary,
        out_dims: int,
        hparams: Dict[str, Any],
) -> StructuredMelBuilder:
    """Build a ``StructuredMelBuilder`` from DiffSinger hparams."""
    return StructuredMelBuilder(
        phoneme_dictionary=phoneme_dictionary,
        out_dims=out_dims,
        sample_rate=int(hparams['audio_sample_rate']),
        hop_size=int(hparams['hop_size']),
        n_fft=int(hparams['fft_size']),
        win_size=int(hparams['win_size']),
        n_mels=int(hparams['audio_num_mel_bins']),
        fmin=float(hparams['fmin']),
        fmax=float(hparams['fmax']),
        structured_mel_args=hparams.get('structured_mel_args'),
    )
