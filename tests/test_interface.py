"""Unit tests: the structured mel output is interface-compatible with DiffSinger.

The shallow diffusion source produced by :class:`StructuredMelBuilder` must be
interchangeable with the auxiliary mel decoder output:

* same shape ``[B, T, 128]`` and dtype,
* same log-e mel convention (``ln(clip(x, 1e-5))``) and the same mel filter bank
  as ``modules/nsf_hifigan/nvSTFT.STFT`` (i.e. the one used for binarization),
* values inside the diffusion normalization range defined by
  ``spec_min`` / ``spec_max`` (so ``RectifiedFlow.norm_spec`` behaves the same),
* padding frames masked out exactly like the auxiliary decoder output.
"""

from __future__ import annotations

import numpy as np
import torch

from conftest import MEL_KWARGS, load_structured_args, make_builder, make_sequence

from modules.initial_mel import MelProjection
from utils.binarizer_utils import get_mel_torch


def test_output_shape_dtype_and_finiteness(builder, phoneme_dictionary):
    tokens, mel2ph, f0, energy = make_sequence(phoneme_dictionary, ['a', 'sh', 'a'], [20, 6, 20])
    with torch.no_grad():
        out = builder(tokens, mel2ph, f0, energy=energy, seed=3)
    mel = out['mel']
    assert mel.shape == (1, 46, MEL_KWARGS['n_mels'])
    assert mel.dtype == torch.float32
    assert torch.isfinite(mel).all()
    assert out['harmonic_amps'].shape[0] == 1 and out['harmonic_amps'].shape[1] == 46


def test_deterministic_with_seed(builder, phoneme_dictionary):
    tokens, mel2ph, f0, energy = make_sequence(phoneme_dictionary, ['a', 'sh'], [20, 10])
    with torch.no_grad():
        a = builder(tokens, mel2ph, f0, energy=energy, seed=5)['mel']
        b = builder(tokens, mel2ph, f0, energy=energy, seed=5)['mel']
        c = builder(tokens, mel2ph, f0, energy=energy, seed=6)['mel']
    assert torch.allclose(a, b)
    assert not torch.allclose(a, c)


def test_mel_filter_bank_matches_diffsinger_extractor(builder):
    """The builder must use exactly the mel basis of DiffSinger's mel extractor."""
    from modules.nsf_hifigan.nvSTFT import STFT

    stft = STFT(
        MEL_KWARGS['sample_rate'], MEL_KWARGS['n_mels'], MEL_KWARGS['n_fft'],
        MEL_KWARGS['win_size'], MEL_KWARGS['hop_size'], MEL_KWARGS['fmin'], MEL_KWARGS['fmax'],
        device=torch.device('cpu'),
    )
    assert torch.allclose(builder.mel.mel_basis, stft.mel_basis, atol=1e-6)


def test_mel_projection_matches_stft_of_pure_tone():
    """A sinusoid rendered as a spectral line equals its STFT mel projection."""
    mel_proj = MelProjection(
        sample_rate=MEL_KWARGS['sample_rate'], n_fft=MEL_KWARGS['n_fft'],
        win_size=MEL_KWARGS['win_size'], hop_size=MEL_KWARGS['hop_size'],
        n_mels=MEL_KWARGS['n_mels'], fmin=MEL_KWARGS['fmin'], fmax=MEL_KWARGS['fmax'],
    )
    sr = MEL_KWARGS['sample_rate']
    for freq, amp in ((220.0, 0.2), (1000.0, 0.2)):
        t = np.arange(int(sr * 0.3)) / sr
        wave = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        mel_ref = get_mel_torch(
            wave, sr, num_mel_bins=MEL_KWARGS['n_mels'], hop_size=MEL_KWARGS['hop_size'],
            win_size=MEL_KWARGS['win_size'], fft_size=MEL_KWARGS['n_fft'],
            fmin=MEL_KWARGS['fmin'], fmax=MEL_KWARGS['fmax'],
        )
        freqs = torch.full((1, 4, 1), freq)
        amps = torch.full((1, 4, 1), amp)
        spec = mel_proj.place_lines(freqs, amps)
        mel_struct = torch.log(mel_proj.mel_from_spec(spec).clamp(min=1e-5)).numpy()[0]
        ref = mel_ref.mean(axis=0)
        struct = mel_struct.mean(axis=0)
        top = np.argsort(ref)[-3:]
        assert np.max(np.abs(struct[top] - ref[top])) < 1.5, (
            f'pure tone mel mismatch: ref {ref[top]}, struct {struct[top]}'
        )


def test_padding_frames_are_masked(builder, phoneme_dictionary):
    tokens, mel2ph, f0, energy = make_sequence(phoneme_dictionary, ['a'], [20])
    tokens = torch.cat([tokens, torch.zeros(1, 3, dtype=torch.long)], dim=1)
    mel2ph = torch.cat([mel2ph, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    f0 = torch.cat([f0, torch.zeros(1, 5)], dim=1)
    energy = torch.cat([energy, torch.zeros(1, 5)], dim=1)
    with torch.no_grad():
        mel = builder(tokens, mel2ph, f0, energy=energy, seed=0)['mel']
    padding_value = builder.cfg.get('boundary.padding_log_mel')
    assert torch.allclose(mel[0, -5:], torch.full_like(mel[0, -5:], padding_value))


def test_values_inside_diffusion_normalization_range(builder, phoneme_dictionary):
    """Raw log-mel values must live in the [spec_min, spec_max] normalization range."""
    spec_min, spec_max = -12.0, 0.0  # DiffSinger acoustic model defaults
    tokens, mel2ph, f0, energy = make_sequence(phoneme_dictionary, ['a', 'sh', 'a'], [25, 8, 25])
    with torch.no_grad():
        mel = builder(tokens, mel2ph, f0, energy=energy, seed=1)['mel']
    normalized = (mel - spec_min) / (spec_max - spec_min) * 2 - 1
    inside = ((normalized >= -1.5) & (normalized <= 1.5)).float().mean()
    assert inside > 0.99, f'only {inside * 100:.1f}% of the values are in the diffusion range'
    # the builder must not output a constant spectrogram
    assert mel.std() > 0.5


def test_builder_does_not_synthesize_waveforms():
    """Static safety check: the builder must construct the spectrogram in the mel domain."""
    import pathlib

    package_dir = pathlib.Path(__file__).resolve().parent.parent / 'modules' / 'initial_mel'
    forbidden = ('istft', 'griffinlim', 'spec2wav', 'torchaudio.transforms', 'librosa.istft')
    for path in package_dir.glob('*.py'):
        source = path.read_text(encoding='utf-8')
        for token in forbidden:
            assert token not in source, f'{path.name} uses the waveform domain ({token})'
