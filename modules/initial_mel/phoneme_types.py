"""Phoneme type classification and soft construction masks.

The structured mel builder never hard-switches between vowels and consonants:
it derives per-phoneme *type weights* (harmonic / noise / silence shares) from
the phoneme type and turns them into frame-level soft masks with a short
cross-fade at every type boundary (see ``boundary_smoother``).

The default classification below covers the opencpop (Mandarin) phone set of
``dictionaries/opencpop-extension.txt``.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------
# Default Mandarin (opencpop) phoneme classification
# ---------------------------------------------------------------------------
#: finals (vowels) of the opencpop pinyin dictionary
DEFAULT_VOWELS: Tuple[str, ...] = (
    'a', 'ai', 'an', 'ang', 'ao', 'e', 'ei', 'en', 'eng', 'er',
    'i', 'i0', 'ia', 'ian', 'iang', 'iao', 'ie', 'in', 'ing', 'iong',
    'ir', 'iu', 'o', 'ong', 'ou',
    'u', 'ua', 'uai', 'uan', 'uang', 'ui', 'un', 'uo',
    'v', 'van', 've', 'vn',
    'E', 'En',
)

#: voiced sonorants (nasals, laterals, approximants and glides)
DEFAULT_SONORANTS: Tuple[str, ...] = ('m', 'n', 'l', 'r', 'y', 'w')

#: unvoiced obstruents (stops, fricatives and affricates)
DEFAULT_UNVOICED_OBSTRUENTS: Tuple[str, ...] = (
    'b', 'p', 'd', 't', 'g', 'k', 'f', 'h',
    'j', 'q', 'x', 'zh', 'ch', 'sh', 'z', 'c', 's',
)

#: voiced obstruents (none in Mandarin, kept for other dictionaries)
DEFAULT_VOICED_OBSTRUENTS: Tuple[str, ...] = ()

VOWEL = 'vowel'
SONORANT = 'sonorant'
VOICED_OBSTRUENT = 'voiced_obstruent'
UNVOICED_OBSTRUENT = 'unvoiced_obstruent'
SILENCE = 'silence'
BREATH = 'breath'

PHONEME_TYPE_NAMES: Tuple[str, ...] = (
    VOWEL, SONORANT, VOICED_OBSTRUENT, UNVOICED_OBSTRUENT, SILENCE, BREATH
)

#: structural masks a phoneme type contributes to
MASK_NAMES: Tuple[str, ...] = ('harmonic', 'noise', 'silence')

DEFAULT_TYPE_WEIGHTS: Dict[str, Dict[str, float]] = {
    VOWEL: {'harmonic': 1.00, 'noise': 0.001, 'silence': 0.00},
    SONORANT: {'harmonic': 0.90, 'noise': 0.03, 'silence': 0.00},
    VOICED_OBSTRUENT: {'harmonic': 0.45, 'noise': 0.30, 'silence': 0.00},
    UNVOICED_OBSTRUENT: {'harmonic': 0.00, 'noise': 1.00, 'silence': 0.00},
    SILENCE: {'harmonic': 0.00, 'noise': 0.00, 'silence': 1.00},
    BREATH: {'harmonic': 0.00, 'noise': 0.85, 'silence': 0.15},
}

DEFAULT_PHONEME_TYPES: Dict[str, str] = {}
DEFAULT_PHONEME_TYPES.update({p: VOWEL for p in DEFAULT_VOWELS})
DEFAULT_PHONEME_TYPES.update({p: SONORANT for p in DEFAULT_SONORANTS})
DEFAULT_PHONEME_TYPES.update({p: VOICED_OBSTRUENT for p in DEFAULT_VOICED_OBSTRUENTS})
DEFAULT_PHONEME_TYPES.update({p: UNVOICED_OBSTRUENT for p in DEFAULT_UNVOICED_OBSTRUENTS})
DEFAULT_PHONEME_TYPES['SP'] = SILENCE
DEFAULT_PHONEME_TYPES['AP'] = BREATH


def classify_phone(phone: str, overrides: Optional[Dict[str, str]] = None) -> str:
    """Classify one phoneme name.

    Handles cross-lingual tags (``zh/a``) and case insensitive matching.
    """
    if overrides:
        if phone in overrides:
            return overrides[phone]
        if '/' in phone and phone.split('/', maxsplit=1)[1] in overrides:
            return overrides[phone.split('/', maxsplit=1)[1]]
    name = phone.split('/', maxsplit=1)[1] if '/' in phone else phone
    if name in DEFAULT_PHONEME_TYPES:
        return DEFAULT_PHONEME_TYPES[name]
    lowered = name.lower()
    if name == name.upper() and len(name) <= 3 and name not in ('SP', 'AP'):
        # unknown short all-caps tag: conservative vowel-like fallback
        return VOWEL
    for key, value in DEFAULT_PHONEME_TYPES.items():
        if key.lower() == lowered:
            return value
    return VOWEL


class PhonemeTypeTable(nn.Module):
    """Per-phoneme type weights, indexed by DiffSinger token id.

    Args:
        phoneme_dictionary: a ``utils.phoneme_utils.PhonemeDictionary``.
        type_weights: mapping ``type name -> {harmonic, noise, silence}``.
        default: fallback type name.
        overrides: explicit ``phoneme name -> type name`` overrides.
        pad_token_id: token id used for padding (row filled with the silence type).
    """

    def __init__(
            self,
            phoneme_dictionary,
            type_weights: Optional[Dict[str, Dict[str, float]]] = None,
            default: str = VOWEL,
            overrides: Optional[Dict[str, str]] = None,
            pad_token_id: int = 0,
    ):
        super().__init__()
        self.default = default
        self.overrides = dict(overrides or {})
        weights = dict(DEFAULT_TYPE_WEIGHTS)
        if type_weights:
            for name, w in type_weights.items():
                merged = dict(weights.get(name, {'harmonic': 0.0, 'noise': 0.0, 'silence': 0.0}))
                merged.update({k: float(v) for k, v in w.items()})
                weights[name] = merged
        self.type_weights = weights

        vocab_size = len(phoneme_dictionary)
        type_ids = torch.full((vocab_size,), -1, dtype=torch.long)
        phone_types: List[str] = []
        phone_names: List[str] = []
        for token_id in range(1, vocab_size):
            phone = phoneme_dictionary.decode_one(token_id, scalar=False)
            if isinstance(phone, (tuple, list)):
                phone = phone[0]
            if phone is None:
                phone_type = SILENCE
                phone_name = 'SP'
            else:
                phone_type = classify_phone(str(phone), self.overrides)
                phone_name = str(phone)
            phone_types.append(phone_type)
            phone_names.append(phone_name)
            type_ids[token_id] = PHONEME_TYPE_NAMES.index(phone_type)
        type_ids[pad_token_id] = PHONEME_TYPE_NAMES.index(SILENCE)
        self.phone_types = phone_types
        self.phone_names = phone_names
        self.register_buffer('type_ids', type_ids, persistent=False)

        mask_table = torch.zeros(vocab_size, len(MASK_NAMES))
        for token_id in range(vocab_size):
            type_name = PHONEME_TYPE_NAMES[int(type_ids[token_id])]
            for j, mask_name in enumerate(MASK_NAMES):
                mask_table[token_id, j] = weights[type_name][mask_name]
        self.register_buffer('mask_table', mask_table, persistent=False)

    def forward(self, token_ids: Tensor) -> Tuple[Tensor, Tensor]:
        """Look up type ids and mask table rows for a token id tensor."""
        valid = (token_ids >= 0) & (token_ids < self.mask_table.shape[0])
        safe_ids = token_ids.clamp(0, self.mask_table.shape[0] - 1)
        masks = self.mask_table[safe_ids] * valid.unsqueeze(-1).to(self.mask_table.dtype)
        types = self.type_ids[safe_ids] * valid.long()
        return types, masks

    def is_vowel_id(self, token_id: int) -> bool:
        return int(self.type_ids[token_id]) == PHONEME_TYPE_NAMES.index(VOWEL)

    def vowel_ids(self) -> Tensor:
        return torch.nonzero(self.type_ids == PHONEME_TYPE_NAMES.index(VOWEL), as_tuple=False).flatten()
