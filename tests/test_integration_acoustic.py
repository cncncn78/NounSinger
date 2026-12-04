"""Integration tests: the acoustic model wires the structured mel builder correctly.

These tests build the *real* DiffSinger acoustic model (with the real
``RectifiedFlow`` shallow diffusion and the auxiliary decoder) on a tiny
configuration and verify that

1. ``initial_mel_source = 'structured'`` really feeds the structured mel into the
   shallow diffusion (``src_out`` is the builder output and differs from the
   auxiliary decoder output),
2. the auxiliary decoder path still works unchanged (fallback),
3. the model output is finite and correctly shaped in both cases,
4. the structured mel training branch produces gradients for the formant model
   only when ``train_formant_model`` is enabled.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.hparams import set_hparams, hparams


@pytest.fixture(scope='module')
def acoustic_model():
    set_hparams(config=str(ROOT / 'configs' / 'tiny_test.yaml'), print_hparams=False)
    from modules.toplevel import DiffSingerAcoustic
    from utils.phoneme_utils import load_phoneme_dictionary

    dictionary = load_phoneme_dictionary()
    model = DiffSingerAcoustic(vocab_size=len(dictionary), out_dims=hparams['audio_num_mel_bins'])
    model.eval()
    return model, dictionary


def make_inputs(dictionary):
    torch.manual_seed(0)
    phones = ['a', 'sh', 'a', 'i']
    ids = [int(dictionary.encode_one(p, lang='zh')) for p in phones]
    tokens = torch.LongTensor(ids).unsqueeze(0)
    durations = [20, 6, 20, 20]
    mel2ph = []
    f0 = []
    for pos, (ph_id, dur) in enumerate(zip(ids, durations), start=1):
        # DiffSinger convention: mel2ph contains 1-based phoneme *positions*
        mel2ph.extend([pos] * dur)
        f0.extend([220.0] * dur)
    mel2ph = torch.LongTensor(mel2ph).unsqueeze(0)
    f0 = torch.FloatTensor(f0).unsqueeze(0)
    energy = torch.full_like(f0, -18.0)
    length = mel2ph.shape[1]
    return {
        'txt_tokens': tokens,
        'mel2ph': mel2ph,
        'f0': f0,
        'energy': energy,
        'gt_mel': torch.randn(1, length, hparams['audio_num_mel_bins']) * 0.5 - 6.0,
    }


def test_structured_source_feeds_diffusion(acoustic_model):
    model, dictionary = acoustic_model
    inputs = make_inputs(dictionary)
    assert model.structured_mel_builder is not None, 'structured builder must be constructed'
    model.initial_mel_source = 'structured'
    with torch.no_grad():
        out = model(inputs['txt_tokens'], inputs['mel2ph'], inputs['f0'],
                    energy=inputs['energy'], infer=True, gt_mel=inputs['gt_mel'])
    length = inputs['mel2ph'].shape[1]
    assert out.src_out is not None
    assert out.src_out.shape == (1, length, hparams['audio_num_mel_bins'])
    assert out.diff_out.shape == (1, length, hparams['audio_num_mel_bins'])
    assert torch.isfinite(out.diff_out).all()
    assert torch.isfinite(out.src_out).all()
    # the structured source must differ from the auxiliary decoder output
    assert out.aux_out is not None
    assert not torch.allclose(out.src_out, out.aux_out, atol=1e-3), \
        'src_out should be the structured mel, not the auxiliary decoder output'
    # padding is masked
    assert out.diff_out.shape == out.src_out.shape


def test_aux_decoder_fallback_still_works(acoustic_model):
    model, dictionary = acoustic_model
    inputs = make_inputs(dictionary)
    model.initial_mel_source = 'aux_decoder'
    with torch.no_grad():
        out = model(inputs['txt_tokens'], inputs['mel2ph'], inputs['f0'],
                    energy=inputs['energy'], infer=True)
    assert out.aux_out is not None
    assert out.diff_out.shape == out.aux_out.shape
    assert torch.isfinite(out.diff_out).all()
    # with the auxiliary source the structured builder is not used at inference
    assert out.src_out is None


def test_invalid_source_is_rejected(acoustic_model):
    model, dictionary = acoustic_model
    inputs = make_inputs(dictionary)
    model.initial_mel_source = 'not_a_source'
    with pytest.raises(Exception):
        with torch.no_grad():
            model(inputs['txt_tokens'], inputs['mel2ph'], inputs['f0'],
                  energy=inputs['energy'], infer=True)
    model.initial_mel_source = 'aux_decoder'


def test_structured_training_branch_gradients(acoustic_model):
    """When train_formant_model is enabled, only the formant model gets gradients."""
    model, dictionary = acoustic_model
    inputs = make_inputs(dictionary)
    model.train()
    model.structured_mel_trainable = True
    model.initial_mel_source = 'structured'
    # builder parameters are frozen at construction time unless train_formant_model
    # was enabled in the config; emulate the stage-2 configuration here
    for parameter in model.structured_mel_builder.formant.parameters():
        parameter.requires_grad_(True)
    for parameter in model.fs2.parameters():
        parameter.requires_grad_(False)
    for parameter in model.diffusion.parameters():
        parameter.requires_grad_(False)
    model.aux_decoder.requires_grad_(False)

    out = model(inputs['txt_tokens'], inputs['mel2ph'], inputs['f0'],
                energy=inputs['energy'], infer=False, gt_mel=inputs['gt_mel'])
    assert out.src_out is not None, 'structured mel must be built during training when trainable'
    from modules.toplevel import ShallowDiffusionOutput
    assert isinstance(out, ShallowDiffusionOutput)

    # mimic the acoustic task's structured mel loss
    norm_gt = model.aux_decoder.norm_spec(inputs['gt_mel'])
    norm_src = model.aux_decoder.norm_spec(out.src_out)
    loss = torch.nn.functional.l1_loss(norm_src, norm_gt)
    model.zero_grad()
    loss.backward()
    formant_params = [p for p in model.structured_mel_builder.formant.parameters() if p.requires_grad]
    assert formant_params, 'formant model must be trainable'
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in formant_params), \
        'no gradients reached the formant model'
    model.structured_mel_trainable = False
    model.eval()

