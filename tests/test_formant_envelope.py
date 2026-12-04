"""Unit tests: the formant envelope is applied multiplicatively.

The formant model predicts F1..F4 (plus bandwidths and gains) per vowel and the
envelope is *multiplied* onto the harmonic amplitudes.  These tests check that

1. the envelope peaks are located at the predicted formant centres,
2. the envelope is applied multiplicatively (harmonic amplitudes are weighted,
   not summed with an independent additive formant layer),
3. the resulting vowel spectral envelope has a physically plausible shape
   (peaks at the formants, monotone-ish decay towards high frequencies).
"""

from __future__ import annotations

import numpy as np
import torch

from conftest import make_sequence, token_id

from modules.initial_mel.formant_envelope import FORMANT_PRIORS_HZ


def envelope_for_vowel(builder, phoneme_dictionary, phone: str):
    ph_id = token_id(phoneme_dictionary, phone)
    token_ids = torch.full((1, 16), ph_id, dtype=torch.long)
    with torch.no_grad():
        env_db = builder.formant.envelope_db(token_ids)
        env_amp = builder.formant(token_ids)
    return env_db[0, 8].numpy(), env_amp[0, 8].numpy(), ph_id


def test_envelope_is_normalized_and_bounded(builder, phoneme_dictionary):
    env_db, env_amp, _ = envelope_for_vowel(builder, phoneme_dictionary, 'a')
    assert np.isclose(env_db.max(), 0.0, atol=1e-5), 'envelope must be normalized to 0 dB'
    assert env_db.min() >= builder.formant.envelope_floor_db - 1e-5
    assert np.all(env_amp > 0) and np.all(env_amp <= 1.0 + 1e-6)


def test_envelope_peaks_at_formant_centres(builder, phoneme_dictionary):
    freqs = builder.mel.freqs_hz.numpy()
    env_db, _, _ = envelope_for_vowel(builder, phoneme_dictionary, 'a')
    f1, f2, f3 = FORMANT_PRIORS_HZ['a'][:3]
    for centre in (f1, f2, f3):
        # the envelope at the formant centre must be clearly above the local valley
        idx = int(np.argmin(np.abs(freqs - centre)))
        window = slice(max(0, idx - 15), min(len(env_db), idx + 16))
        local_peak = env_db[window].max()
        assert env_db[idx] > local_peak - 3.0, (
            f'formant at {centre:.0f} Hz is not a local peak: {env_db[idx]:.1f} dB vs {local_peak:.1f} dB'
        )


def test_envelope_is_multiplicative_on_harmonics(builder, phoneme_dictionary):
    """Harmonic amplitudes must be weighted by the envelope, not added."""
    phones = ['a']
    tokens, mel2ph, f0, energy = make_sequence(
        phoneme_dictionary, phones, [24], f0_value=220.0
    )
    with torch.no_grad():
        out = builder(tokens, mel2ph, f0, energy=energy, seed=0)
    amps = out['harmonic_amps'][0, 12]          # [N]
    freqs = out['harmonic_freqs'][0, 12]
    env_db = out['envelope_db'][0, 12]          # [n_freqs]
    bin_pos = (freqs / builder.mel.freq_resolution).round().long()
    env_at_harmonics_db = env_db[bin_pos.clamp(max=builder.mel.n_freqs - 1)]

    # normalize both to dB relative to the strongest harmonic
    amps_db = 20 * torch.log10(amps.clamp(min=1e-10))
    amps_db = amps_db - amps_db.max()
    rolloff_db = 20 * torch.log10(
        builder.harmonic.harmonic_amplitudes(f0)[1][0, 12].clamp(min=1e-10)
    )
    rolloff_db = rolloff_db - rolloff_db.max()
    predicted = rolloff_db + env_at_harmonics_db
    predicted = predicted - predicted.max()
    valid = amps > 0
    assert valid.sum() > 5
    residual = (amps_db[valid] - predicted[valid]).abs()
    assert residual.max() < 1.5, (
        'harmonic amplitudes are not the product of rolloff and envelope: '
        f'max residual {residual.max():.2f} dB'
    )


def test_vowel_spectral_envelope_shape(builder, phoneme_dictionary):
    """The structured vowel spectrum must show formant structure and decay at HF."""
    freqs = builder.mel.freqs_hz.numpy()
    for phone in ('a', 'i', 'u'):
        env_db, _, _ = envelope_for_vowel(builder, phoneme_dictionary, phone)
        priors = FORMANT_PRIORS_HZ[phone]
        # first two formants are within 6 dB of the envelope maximum
        for centre in priors[:2]:
            idx = int(np.argmin(np.abs(freqs - centre)))
            assert env_db[idx] > -6.0, f'{phone}: formant {centre:.0f} Hz is too weak ({env_db[idx]:.1f} dB)'
        # the envelope decays by the high frequency shelf region
        low = env_db[(freqs > 500) & (freqs < 3000)].max()
        high = env_db[(freqs > 8000) & (freqs < 12000)].mean()
        assert high < low - 8.0, f'{phone}: no high frequency decay ({high:.1f} vs {low:.1f} dB)'
        # ... but is not collapsed to silence (no "hollow" initial mel)
        assert high > -40.0


def test_different_vowels_have_different_envelopes(builder, phoneme_dictionary):
    env_a, _, _ = envelope_for_vowel(builder, phoneme_dictionary, 'a')
    env_i, _, _ = envelope_for_vowel(builder, phoneme_dictionary, 'i')
    assert not np.allclose(env_a, env_i, atol=0.5)
    # /i/ has a weak F1 and a strong F2 around 2400 Hz: the second formant must
    # clearly dominate the valley between F1 and F2.
    freqs = builder.mel.freqs_hz.numpy()
    valley = env_i[(freqs > 800) & (freqs < 1500)].mean()
    f2 = env_i[(freqs > 2200) & (freqs < 2600)].max()
    assert f2 > valley + 6.0, f'/i/: F2 ({f2:.1f} dB) not above the F1-F2 valley ({valley:.1f} dB)'
