"""Configuration handling for the structured mel builder.

All construction parameters live in YAML (``configs/structured_mel.yaml`` under
the ``structured_mel_args`` key).  The defaults below are used when a key is
missing so that old configurations keep loading, and they document the complete
parameter surface of the builder.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional


DEFAULT_STRUCTURED_MEL_ARGS: Dict[str, Any] = {
    'enabled': True,
    'train_formant_model': False,
    'seed': 1234,
    'mel': {
        'log_floor': -11.5,
        'vmin': -14.0,
        'vmax': 4.0,
    },
    'phoneme_types': {
        'default': 'vowel',
        'type_weights': {},
        'overrides': {},
    },
    'f0': {
        'jitter_cents': 7.0,
        'jitter_max_cents': 30.0,
        'jitter_rate_hz': 5.5,
        'min_hz': 60.0,
        'max_hz': 1600.0,
        'voiced_threshold_hz': 30.0,
    },
    'harmonic': {
        'num_harmonics': 120,
        'rolloff_db_per_oct': -6.0,
        'reference_harmonic': 1,
        'line_width_bins': 2.0,
        'nyquist_margin': 0.95,
        'harmonic_floor_db': -60.0,
        # Power normalization: make the rendered harmonic power match the
        # amplitude allocated to the harmonic branch (physics, not a fitted gain).
        'normalize_power': True,
        # Optional calibration gain of the harmonic branch (dB).
        'harmonic_gain_db': 0.0,
    },
    'formant': {
        'num_formants': 4,
        'envelope_floor_db': -42.0,
        'normalize_envelope': True,
        'bandwidth_scale': 1.0,
        'resonator_sigma_oct': 0.0,
        'use_context_net': True,
        'tilt_db_per_oct': -4.0,
        'tilt_reference_hz': 1000.0,
        'priors': None,
    },
    'noise': {
        'noise_level_db': -6.0,
        'noise_gain_db': 0.0,
        'power_consistent': True,
        'tilt_db_per_oct': 0.0,
        'fricative_tilt_db_per_oct': 5.0,
        'silence_floor_db': -58.0,
        'breathiness_gain': 0.6,
        'smooth_bins': 3,
        'low_cut_hz': 0.0,
        'low_cut_db_per_oct': 24.0,
        'template': None,
    },
    'energy': {
        'source': 'variance',
        'floor_db': -55.0,
        # Offset applied to the (dB) energy curve before it becomes a linear gain.
        'offset_db': 0.0,
        'voicing_gain': 0.0,
        'attack_frames': 2,
        'release_frames': 3,
        # extra temporal smoothing (frames) of the loudness envelope
        'smooth_frames': 5,
    },
    'boundary': {
        'transition_frames': 3,
        'max_transition_frames': 4,
        'max_log_energy_step_db': 2.5,
        'padding_log_mel': -11.5,
    },
    'postprocess': {
        'log_compression': True,
        'output_gain_db': 0.0,
        'edge_fade_frames': 2,
    },
}

#: per-phoneme-type loudness priors used when no energy curve is available
ENERGY_PRIOR_DB: Dict[str, float] = {
    'vowel': 0.0,
    'sonorant': -3.0,
    'voiced_obstruent': -6.0,
    'unvoiced_obstruent': -2.0,
    'silence': -60.0,
    'breath': -12.0,
}


def deep_merge(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    if not override:
        return out
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class StructuredMelConfig:
    """Merged, validated view of ``hparams['structured_mel_args']``."""

    def __init__(self, args: Optional[Dict[str, Any]] = None):
        self.args = deep_merge(DEFAULT_STRUCTURED_MEL_ARGS, args or {})
        self._validate()

    # ------------------------------------------------------------------
    def section(self, name: str) -> Dict[str, Any]:
        return self.args[name]

    def get(self, dotted_key: str, default: Any = None) -> Any:
        node: Any = self.args
        for part in dotted_key.split('.'):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def enabled(self) -> bool:
        return bool(self.args['enabled'])

    @property
    def seed(self) -> int:
        return int(self.args['seed'])

    @property
    def train_formant_model(self) -> bool:
        return bool(self.args.get('train_formant_model', False))

    def _validate(self) -> None:
        boundary = self.section('boundary')
        transition = int(boundary['transition_frames'])
        max_transition = int(boundary['max_transition_frames'])
        if not 2 <= transition <= max_transition:
            raise ValueError(
                f'boundary.transition_frames must be in [2, {max_transition}], got {transition}'
            )
        mel = self.section('mel')
        if not mel['vmin'] < mel['vmax']:
            raise ValueError('mel.vmin must be smaller than mel.vmax')
        if mel['log_floor'] > mel['vmax']:
            raise ValueError('mel.log_floor must not exceed mel.vmax')
        if int(self.section('harmonic')['num_harmonics']) < 1:
            raise ValueError('harmonic.num_harmonics must be >= 1')
        if float(self.section('harmonic')['nyquist_margin']) <= 0:
            raise ValueError('harmonic.nyquist_margin must be positive')
        if self.section('energy')['source'] not in ('variance', 'phoneme_prior'):
            raise ValueError(
                "energy.source must be 'variance' or 'phoneme_prior', "
                f"got {self.section('energy')['source']}"
            )
        if float(self.section('formant')['envelope_floor_db']) > 0:
            raise ValueError('formant.envelope_floor_db must be <= 0')

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self.args)
