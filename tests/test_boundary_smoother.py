"""Unit tests: no energy jump at vowel/consonant boundaries.

The builder must not hard-cut phone types per frame: it builds soft masks and
cross-fades them over 2-4 frames, so both the spectral shape and the frame
energy stay continuous across vowel/consonant and voiced/unvoiced boundaries.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import make_builder, make_sequence, load_structured_args

from modules.initial_mel.config import StructuredMelConfig


def frame_energy(mel: torch.Tensor) -> np.ndarray:
    """Mean log-e mel value per frame (a proxy of the frame loudness)."""
    return mel[0].mean(dim=-1).numpy()


def build_sequence(phoneme_dictionary, phones, durations, f0_value=220.0):
    return make_sequence(phoneme_dictionary, phones, durations, f0_value=f0_value)


def test_soft_masks_cross_fade_at_vowel_consonant_boundary(phoneme_dictionary, structured_args):
    phones = ['a', 'sh', 'a']
    durations = [30, 8, 30]
    tokens, mel2ph, f0, energy = build_sequence(phoneme_dictionary, phones, durations)
    builder = make_builder(phoneme_dictionary, structured_args)
    with torch.no_grad():
        out = builder(tokens, mel2ph, f0, energy=energy, seed=7)

    harmonic = out['harmonic_mask'][0].numpy()
    boundary = durations[0]
    transition = int(structured_args['boundary']['transition_frames'])
    region = harmonic[boundary - transition:boundary + transition + 1]
    # some frames of the transition are partially harmonic and partially noise
    partial = np.sum((region > 0.05) & (region < 0.95))
    assert partial >= max(2, transition - 1), (
        f'expected a {transition}-frame cross-fade, got {partial} partial frames: {np.round(region, 2)}'
    )
    # and the transition is monotone (no oscillation)
    diffs = np.diff(harmonic[boundary - transition - 1:boundary + transition + 1])
    assert np.all(diffs <= 1e-4), f'harmonic mask transition is not monotone: {np.round(diffs, 3)}'


def test_no_energy_jump_at_boundaries(phoneme_dictionary, structured_args):
    phones = ['a', 'sh', 'a']
    durations = [30, 8, 30]
    tokens, mel2ph, f0, energy = build_sequence(phoneme_dictionary, phones, durations)
    smoothed = make_builder(phoneme_dictionary, structured_args)
    with torch.no_grad():
        out_smooth = smoothed(tokens, mel2ph, f0, energy=energy, seed=7)

    e = frame_energy(out_smooth['mel'])
    boundary = durations[0]
    # Onset/offset are intentionally faded towards the padding value, so they are
    # excluded here: the test is about the *interior* phone boundaries.
    fade = int(structured_args['postprocess']['edge_fade_frames'])
    interior = e[fade:len(e) - fade]
    steps = np.abs(np.diff(interior))
    local = steps[boundary - fade - 3:boundary - fade + 3]
    assert local.max() < 2.5, (
        f'energy jump of {local.max():.2f} log-e units at the vowel/consonant boundary'
    )
    assert np.percentile(steps, 95) < 0.8, (
        f'interior energy steps are too sharp: p95={np.percentile(steps, 95):.2f}'
    )
    # the cross-fade must be smoother than a (near) hard switch on the same input
    short_args = load_structured_args({'boundary': {
        'transition_frames': 2, 'max_transition_frames': 4}})
    short = make_builder(phoneme_dictionary, short_args)
    tokens2, mel2ph2, f02, energy2 = build_sequence(phoneme_dictionary, phones, durations)
    with torch.no_grad():
        out_short = short(tokens2, mel2ph2, f02, energy=energy2, seed=7)
    e_short = frame_energy(out_short['mel'])[fade:len(e) - fade]
    short_steps = np.abs(np.diff(e_short))
    assert local.max() <= short_steps[boundary - fade - 3:boundary - fade + 3].max() + 1e-4


def test_transition_width_is_configurable_2_to_4(phoneme_dictionary):
    phones = ['a', 'sh']
    durations = [30, 10]
    tokens, mel2ph, f0, energy = build_sequence(phoneme_dictionary, phones, durations)
    widths = {}
    for transition in (2, 3, 4):
        args = load_structured_args({'boundary': {
            'transition_frames': transition, 'max_transition_frames': 4}})
        builder = make_builder(phoneme_dictionary, args)
        with torch.no_grad():
            out = builder(tokens, mel2ph, f0, energy=energy, seed=11)
        harmonic = out['harmonic_mask'][0].numpy()
        partial = int(np.sum((harmonic[durations[0] - 5:durations[0] + 5] > 0.05) &
                             (harmonic[durations[0] - 5:durations[0] + 5] < 0.95)))
        widths[transition] = partial
    assert widths[2] <= widths[3] <= widths[4]
    assert 1 <= widths[2] <= 3
    assert 2 <= widths[4] <= 6


def test_invalid_transition_width_is_rejected():
    with pytest.raises(ValueError):
        StructuredMelConfig({'boundary': {'transition_frames': 1, 'max_transition_frames': 4}})
    with pytest.raises(ValueError):
        StructuredMelConfig({'boundary': {'transition_frames': 5, 'max_transition_frames': 4}})


def test_energy_continuity_limiter():
    from modules.initial_mel.boundary_smoother import BoundarySmoother

    smoother = BoundarySmoother({'transition_frames': 3, 'max_log_energy_step_db': 2.0})
    curve = torch.zeros(1, 20)
    curve[0, 10:] = 10.0  # a 10 dB cliff
    limited = smoother.limit_log_energy(curve)
    steps = (limited[0, 1:] - limited[0, :-1]).abs()
    assert steps.max() <= 2.0 + 1e-4

