"""Unit tests: harmonic peak positions must follow F0.

The structured mel builder renders harmonics ``n * F0`` as spectral lines on the
FFT grid and integrates them with the mel filter bank.  These tests verify that

1. the harmonic frequencies are exact multiples of F0,
2. each spectral line lands on the expected FFT bin (the line placement kernel
   is centred on ``n * F0``),
3. after the mel projection the harmonic peaks of the structured mel coincide
   with the harmonic peaks of the *ground truth mel* of a synthesized harmonic
   tone (which is what physically anchors the structured mel to F0).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import MEL_KWARGS, make_sequence, token_id

from modules.initial_mel import MelProjection
from utils.binarizer_utils import get_mel_torch


@pytest.mark.parametrize('f0_value', [110.0, 220.0, 440.0, 660.0])
def test_harmonic_frequencies_are_multiples_of_f0(builder, f0_value):
    f0 = torch.full((1, 8), f0_value)
    freqs, rolloff = builder.harmonic.harmonic_amplitudes(f0)
    n = torch.arange(1, freqs.shape[-1] + 1, dtype=freqs.dtype)
    expected = n.view(1, 1, -1) * f0_value
    nyquist = builder.mel.sample_rate / 2 * builder.harmonic.nyquist_margin
    valid = (expected <= nyquist)
    assert torch.allclose(freqs[:, :, valid[0, 0]], expected.view(1, 1, -1)[:, :, valid[0, 0]], atol=1e-3)
    # the rolloff is strictly decreasing for a negative dB/oct slope (below Nyquist)
    valid_rolloff = rolloff[0, 0, valid[0, 0]]
    assert torch.all(valid_rolloff[1:] < valid_rolloff[:-1])


def test_spectral_lines_land_on_expected_fft_bins(builder):
    mel = builder.mel
    f0_value = 300.0
    n_harm = 12
    freqs = torch.arange(1, n_harm + 1, dtype=torch.float32).view(1, 1, -1) * f0_value
    amps = torch.ones_like(freqs) * 0.1
    spec = mel.place_lines(freqs, amps, width_bins=builder.harmonic.line_width_bins)[0, 0]

    bin_positions = (freqs[0, 0] / mel.freq_resolution).numpy()
    for i, pos in enumerate(bin_positions):
        lo = max(0, int(np.floor(pos)) - 2)
        hi = min(mel.n_freqs, int(np.ceil(pos)) + 3)
        peak = int(torch.argmax(spec[lo:hi])) + lo
        assert abs(peak - pos) <= 1.5, f'harmonic {i + 1} peak {peak} != expected bin {pos:.2f}'


@pytest.mark.parametrize('f0_value', [220.0, 330.0])
def test_structured_mel_harmonic_peaks_match_ground_truth(builder, phoneme_dictionary, f0_value):
    """The structured mel must reproduce the harmonic peak positions of a real STFT."""
    duration = 0.5
    sr = builder.sample_rate
    t = np.arange(int(sr * duration)) / sr
    n_harm = int(builder.mel.fmax / f0_value)
    amps = np.arange(1, n_harm + 1) ** -1.0 * 0.05
    wave = np.zeros_like(t)
    for i, amp in enumerate(amps, start=1):
        wave += amp * np.sin(2 * np.pi * i * f0_value * t)
    wave = wave / np.abs(wave).max() * 0.3
    wave = wave.astype(np.float32)

    mel_gt = get_mel_torch(
        wave, sr, num_mel_bins=MEL_KWARGS['n_mels'], hop_size=MEL_KWARGS['hop_size'],
        win_size=MEL_KWARGS['win_size'], fft_size=MEL_KWARGS['n_fft'],
        fmin=MEL_KWARGS['fmin'], fmax=MEL_KWARGS['fmax'],
    )
    length = mel_gt.shape[0]
    energy = np.full(length, 20 * np.log10(np.sqrt(np.mean(wave ** 2)) + 1e-8), dtype=np.float32)

    a_id = token_id(phoneme_dictionary, 'a')
    tokens = torch.LongTensor([[a_id]])
    mel2ph = torch.full((1, length), a_id, dtype=torch.long)
    f0 = torch.full((1, length), f0_value)
    with torch.no_grad():
        out = builder(tokens, mel2ph, f0, energy=torch.from_numpy(energy).unsqueeze(0), seed=0)
    mel_struct = out['mel'][0].numpy()

    frame = length // 2
    gt_row = mel_gt[frame]
    struct_row = mel_struct[frame]
    centers = builder.mel.mel_center_freqs().numpy()
    # only inspect the low harmonics, whose mel filters are narrow enough to
    # resolve a single harmonic (above ~1.5 kHz adjacent harmonics share filters)
    checked = 0
    for n in range(1, 7):
        freq = n * f0_value
        if freq > 1500:
            break
        bin_estimate = int(np.argmin(np.abs(centers - freq)))
        lo, hi = max(1, bin_estimate - 2), min(len(gt_row) - 1, bin_estimate + 3)
        gt_peak = int(np.argmax(gt_row[lo:hi])) + lo
        struct_peak = int(np.argmax(struct_row[lo:hi])) + lo
        assert abs(gt_peak - struct_peak) <= 2, (
            f'harmonic {n} ({freq:.0f} Hz): GT peak mel bin {gt_peak}, '
            f'structured peak mel bin {struct_peak}'
        )
        checked += 1
    assert checked >= 3


def test_peak_positions_shift_with_f0(builder, phoneme_dictionary):
    """A different F0 must move the mel-domain peaks accordingly."""
    a_id = token_id(phoneme_dictionary, 'a')
    length = 32
    tokens = torch.LongTensor([[a_id]])
    mel2ph = torch.full((1, length), a_id, dtype=torch.long)
    energy = torch.full((1, length), -18.0)
    centers = builder.mel.mel_center_freqs()

    def peak_bin(f0_value):
        with torch.no_grad():
            out = builder(tokens, mel2ph, torch.full((1, length), f0_value),
                          energy=energy, seed=0)
        row = out['mel'][0, 16]
        # inspect a window around the second harmonic
        freq = 2 * f0_value
        center = int(torch.argmin((centers - freq).abs()))
        lo, hi = max(1, center - 3), min(row.shape[0] - 1, center + 4)
        return int(torch.argmax(row[lo:hi])) + lo

    low = peak_bin(200.0)
    high = peak_bin(400.0)
    assert high > low
