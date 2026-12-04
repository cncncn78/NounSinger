"""Shared pytest fixtures for the structured mel tests.

The tests are deliberately independent from the DiffSinger global ``hparams``:
they construct the builder from the YAML configuration file directly so that
they can run without any dataset or checkpoint.
"""

from __future__ import annotations

import pathlib
import sys

import pytest
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.initial_mel import StructuredMelBuilder  # noqa: E402
from modules.initial_mel.config import StructuredMelConfig, deep_merge  # noqa: E402
from utils.phoneme_utils import PhonemeDictionary  # noqa: E402

CONFIG_PATH = ROOT / 'configs' / 'structured_mel.yaml'
DICTIONARY_PATH = ROOT / 'dictionaries' / 'opencpop-extension.txt'

MEL_KWARGS = dict(
    sample_rate=44100,
    hop_size=512,
    n_fft=2048,
    win_size=2048,
    n_mels=128,
    fmin=40.0,
    fmax=16000.0,
)


def load_structured_args(overrides: dict = None) -> dict:
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    args = config['structured_mel_args']
    if overrides:
        args = deep_merge(args, overrides)
    return args


@pytest.fixture(scope='session')
def phoneme_dictionary() -> PhonemeDictionary:
    return PhonemeDictionary(dictionaries={'zh': DICTIONARY_PATH})


@pytest.fixture(scope='session')
def structured_args() -> dict:
    return load_structured_args()


def make_builder(phoneme_dictionary, structured_args: dict, mel_kwargs: dict = None) -> StructuredMelBuilder:
    kwargs = dict(MEL_KWARGS)
    if mel_kwargs:
        kwargs.update(mel_kwargs)
    builder = StructuredMelBuilder(
        phoneme_dictionary=phoneme_dictionary,
        out_dims=kwargs['n_mels'],
        **kwargs,
        structured_mel_args=structured_args,
    )
    builder.eval()
    return builder


@pytest.fixture()
def builder(phoneme_dictionary, structured_args) -> StructuredMelBuilder:
    return make_builder(phoneme_dictionary, structured_args)


def token_id(phoneme_dictionary, phone: str) -> int:
    return int(phoneme_dictionary.encode_one(phone, lang='zh'))


def make_sequence(phoneme_dictionary, phones, durations, f0_value=220.0,
                  unvoiced=('sh', 's', 'x', 'p', 't', 'k', 'c', 'ch', 'q')):
    """Build tokens/mel2ph/f0/energy tensors for a synthetic phone sequence."""
    ids = [token_id(phoneme_dictionary, p) for p in phones]
    tokens = torch.LongTensor(ids).unsqueeze(0)
    mel2ph = []
    f0 = []
    for pos, (ph_id, ph, dur) in enumerate(zip(ids, phones, durations), start=1):
        # DiffSinger convention: mel2ph contains 1-based phoneme positions
        mel2ph.extend([pos] * dur)
        f0.extend([0.0 if ph in unvoiced else f0_value] * dur)
    mel2ph = torch.LongTensor(mel2ph).unsqueeze(0)
    f0 = torch.FloatTensor(f0).unsqueeze(0)
    energy = torch.full_like(f0, -18.0)
    return tokens, mel2ph, f0, energy

