"""Numerical robustness tests for the structured mel builder.

The builder is trained on padded batches that contain:
  * padding frames (``mel2ph == 0``),
  * digital silence frames whose energy is ``-inf`` dB (log of rms == 0).

These cases used to produce ``0 * inf = nan`` gradients (clamp-after-sqrt,
masking by multiplication on a -inf curve).  The tests below pin the fixed
behaviour: the output and **all gradients** must stay finite.
"""

from __future__ import annotations

import torch
import pytest

from conftest import load_structured_args, make_builder


def make_padded_batch(phoneme_dictionary):
    """Two utterances, the second one padded to the length of the first."""
    a_id = int(phoneme_dictionary.encode_one('a', lang='zh'))
    sh_id = int(phoneme_dictionary.encode_one('sh', lang='zh'))
    tokens = torch.LongTensor([[a_id, sh_id, a_id], [a_id, 0, 0]])
    # mel2ph holds 1-based phoneme positions; 0 = padding
    mel2ph = torch.LongTensor([
        [1] * 10 + [2] * 4 + [3] * 10,
        [1] * 24,
    ])
    f0 = torch.full((2, 24), 220.0)
    f0[1, 2:6] = 0.0                 # unvoiced consonant
    energy = torch.full((2, 24), -18.0)
    energy[0, 5] = float('-inf')     # digital silence -> -inf energy
    energy[0, 6] = float('nan')      # corrupt value for robustness
    energy[1, 20:] = 0.0             # padding value used by the collater
    gt = torch.full((2, 24, 128), -6.0)
    return tokens, mel2ph, f0, energy, gt


def test_finite_output_and_gradients_with_padded_batch(phoneme_dictionary):
    args = load_structured_args({'enabled': True, 'train_formant_model': True})
    builder = make_builder(phoneme_dictionary, args)
    for parameter in builder.parameters():
        parameter.requires_grad_(True)
    tokens, mel2ph, f0, energy, gt = make_padded_batch(phoneme_dictionary)

    out = builder(tokens, mel2ph, f0, energy=energy, seed=1234)
    mel = out['mel']
    assert torch.isfinite(mel).all(), 'structured mel contains non-finite values'
    loss = torch.nn.functional.l1_loss(mel, gt)
    assert torch.isfinite(loss)
    builder.zero_grad()
    loss.backward()
    for name, parameter in builder.named_parameters():
        if parameter.grad is None:
            continue
        assert torch.isfinite(parameter.grad).all(), f'non-finite gradient in {name}'


def test_finite_output_without_energy(phoneme_dictionary):
    """The phoneme-prior fallback must also stay finite on padded batches."""
    args = load_structured_args({
        'enabled': True,
        'energy': {'source': 'phoneme_prior'},
    })
    builder = make_builder(phoneme_dictionary, args)
    tokens, mel2ph, f0, _, _ = make_padded_batch(phoneme_dictionary)
    with torch.no_grad():
        mel = builder(tokens, mel2ph, f0, energy=None, seed=1234)['mel']
    assert torch.isfinite(mel).all()
