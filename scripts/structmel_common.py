"""Shared helpers for the structured mel evaluation / A/B / k-sweep scripts.

All helpers work on the *raw* opencpop dataset produced by
``scripts/prepare_opencpop.py`` and compute the ground truth features with
DiffSinger's own extractors (``utils.binarizer_utils``), so the evaluation is
consistent with training and binarization.
"""

from __future__ import annotations

import csv
import json
import pathlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from utils.hparams import hparams
from utils.phoneme_utils import load_phoneme_dictionary


def read_raw_metadata(raw_data_dir: pathlib.Path) -> Dict[str, Tuple[List[str], List[float]]]:
    meta: Dict[str, Tuple[List[str], List[float]]] = {}
    csv_path = raw_data_dir / 'transcriptions.csv'
    with open(csv_path, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            meta[row['name']] = (
                row['ph_seq'].split(),
                [float(x) for x in row['ph_dur'].split()],
            )
    return meta


def dataset_raw_dir() -> pathlib.Path:
    return pathlib.Path(hparams['datasets'][0]['raw_data_dir'])


def valid_names() -> List[str]:
    """Validation utterance names as configured by the (generated) experiment config."""
    raw = dataset_raw_dir()
    meta = read_raw_metadata(raw)
    prefixes = hparams['datasets'][0].get('test_prefixes', [])
    names = [n for n in meta if any(n.startswith(str(p)) for p in prefixes)]
    if not names:
        names = sorted(meta.keys())[-min(100, len(meta)):]
    return sorted(names)


def load_phoneme_dictionary_cached():
    return load_phoneme_dictionary()


class UtteranceFeatures:
    """Ground truth features of one utterance, extracted like the binarizer does."""

    __slots__ = ('name', 'tokens', 'mel2ph', 'f0', 'uv', 'energy', 'mel', 'ph_seq', 'ph_dur')

    def __init__(self, name, tokens, mel2ph, f0, uv, energy, mel, ph_seq, ph_dur):
        self.name = name
        self.tokens = tokens
        self.mel2ph = mel2ph
        self.f0 = f0
        self.uv = uv
        self.energy = energy
        self.mel = mel
        self.ph_seq = ph_seq
        self.ph_dur = ph_dur

    @property
    def length(self) -> int:
        return self.mel.shape[0]


def extract_utterance(
        name: str,
        raw_data_dir: pathlib.Path,
        metadata: Dict[str, Tuple[List[str], List[float]]],
        phoneme_dictionary,
        device: torch.device,
        pitch_extractor=None,
) -> UtteranceFeatures:
    """Extract GT mel / f0 / energy / mel2ph of one utterance."""
    import librosa

    from modules.fastspeech.tts_modules import LengthRegulator
    from modules.pe import get_pitch_extractor
    from utils.binarizer_utils import (
        dur_sec_to_frames, get_energy_librosa, get_mel_torch,
    )

    ph_seq, ph_dur = metadata[name]
    wav_path = raw_data_dir / 'wavs' / f'{name}.wav'
    wav, _ = librosa.load(str(wav_path), sr=hparams['audio_sample_rate'], mono=True)
    mel = get_mel_torch(
        wav, hparams['audio_sample_rate'],
        num_mel_bins=hparams['audio_num_mel_bins'], hop_size=hparams['hop_size'],
        win_size=hparams['win_size'], fft_size=hparams['fft_size'],
        fmin=hparams['fmin'], fmax=hparams['fmax'], device=device,
    )
    length = mel.shape[0]
    if pitch_extractor is None:
        pitch_extractor = get_pitch_extractor(hparams['pe'], hparams['pe_ckpt'], device=device)
    f0, uv = pitch_extractor.get_pitch(
        wav, samplerate=hparams['audio_sample_rate'], length=length,
        hop_size=hparams['hop_size'], f0_min=hparams['f0_min'], f0_max=hparams['f0_max'],
        interp_uv=True,
    )
    energy = get_energy_librosa(
        wav, length, hop_size=hparams['hop_size'], win_size=hparams['win_size']
    ).astype(np.float32)
    tokens = torch.LongTensor([phoneme_dictionary.encode(ph_seq, lang='zh')])
    timestep = hparams['hop_size'] / hparams['audio_sample_rate']
    durations = dur_sec_to_frames(np.array(ph_dur, np.float32), timestep, device=device)[None]
    mel2ph = LengthRegulator()(durations, tokens == 0)
    if mel2ph.size(1) < length:
        mel2ph = torch.cat([mel2ph, mel2ph[:, -1:].repeat(1, length - mel2ph.size(1))], dim=1)
    mel2ph = mel2ph[:, :length]
    return UtteranceFeatures(
        name=name,
        tokens=tokens,
        mel2ph=mel2ph,
        f0=torch.from_numpy(np.asarray(f0, np.float32)).unsqueeze(0),
        # ``uv`` is True on unvoiced frames (DiffSinger convention)
        uv=torch.from_numpy(np.asarray(uv, bool)).unsqueeze(0),
        energy=torch.from_numpy(energy).unsqueeze(0),
        mel=mel,
        ph_seq=ph_seq,
        ph_dur=ph_dur,
    )


def run_builder(builder, features: UtteranceFeatures, seed: int = 1234) -> Dict[str, torch.Tensor]:
    with torch.no_grad():
        return builder(
            features.tokens, features.mel2ph, features.f0,
            energy=features.energy, seed=seed,
        )


def save_mel_plot(
        path: pathlib.Path,
        mel_gt: np.ndarray,
        mel_struct: np.ndarray,
        title: str,
        vmin: float = -14.0,
        vmax: float = 4.0,
) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for ax, spec, name in (
            (axes[0], mel_gt.T, f'{title} - GT mel'),
            (axes[1], mel_struct.T, f'{title} - structured mel'),
            (axes[2], (mel_struct - mel_gt).T, 'difference (struct - gt)'),
    ):
        im = ax.imshow(spec, origin='lower', aspect='auto', cmap='magma', vmin=vmin, vmax=vmax)
        ax.set_title(name)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_curve_plot(path: pathlib.Path, title: str, **curves: np.ndarray) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 3.5))
    for label, curve in curves.items():
        ax.plot(np.asarray(curve), label=label, linewidth=0.9)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_json(path: pathlib.Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


def build_noise_template(
        features_list: Sequence[UtteranceFeatures],
        n_freqs: int,
        mel_center_freqs: np.ndarray,
        max_utts: int = 40,
) -> np.ndarray:
    """Extract a DiffSinger-consistent noise spectral template from the dataset.

    The template is the average mel spectrum of *unvoiced* frames (``f0 == 0``
    before interpolation), mapped back to the FFT grid and expressed in dB
    relative to its maximum.  Feeding it to the noise filler makes the noise
    branch inherit the spectral colour of the dataset's own noise component
    (which is what DiffSinger's harmonic/noise separation sees).
    """
    spectra = []
    for feat in features_list[:max_utts]:
        if feat.uv is None:
            continue
        uv = feat.uv[0].numpy()
        if uv.sum() < 5:
            continue
        unvoiced_mel = feat.mel[uv]
        if unvoiced_mel.max() <= -11.0:
            continue
        spectra.append(unvoiced_mel.mean(axis=0))
    if not spectra:
        return np.zeros(n_freqs, dtype=np.float32)
    mel_template = np.mean(spectra, axis=0)
    freqs = np.linspace(0.0, hparams['audio_sample_rate'] / 2.0, n_freqs)
    template = np.interp(freqs, mel_center_freqs, mel_template)
    template = template - template.max()
    return np.clip(template, -60.0, 0.0).astype(np.float32)


def summarize_rows(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    from modules.initial_mel.metrics import summarize
    return summarize(rows)


# ---------------------------------------------------------------------------
# controlled A/B inference helpers
# ---------------------------------------------------------------------------
def features_to_ds_param(feat: UtteranceFeatures) -> Dict[str, object]:
    """Convert ground truth features into a DiffSinger ``.ds`` style parameter dict.

    Using the ground truth F0 / durations / energy keeps every conditioning
    signal fixed, so that an A/B test only varies the *initial mel source*.
    """
    frame_rate = hparams['audio_sample_rate'] / hparams['hop_size']
    timestep = str(1.0 / frame_rate)
    f0 = feat.f0[0].numpy()
    param: Dict[str, object] = {
        'ph_seq': ' '.join(feat.ph_seq),
        'ph_dur': ' '.join(f'{float(d):.6f}' for d in feat.ph_dur),
        'f0_seq': ' '.join(f'{float(x):.4f}' for x in f0),
        'f0_timestep': timestep,
    }
    if hparams.get('use_energy_embed', False):
        energy = feat.energy[0].numpy()
        param['energy'] = ' '.join(f'{float(x):.4f}' for x in energy)
        param['energy_timestep'] = timestep
    return param


def infer_utt_with_source(
        infer_ins,
        feat: UtteranceFeatures,
        source: str,
        depth: Optional[float] = None,
        sampling_steps: Optional[int] = None,
        seed: int = 1234,
) -> Dict[str, Optional[np.ndarray]]:
    """Run the acoustic model for one utterance with a given initial mel source.

    Every conditioning curve (F0, durations, energy) is fixed to the ground truth
    so the comparison only varies the initial mel source and/or the shallow
    diffusion depth.

    Returns a dict with the auxiliary decoder mel, the source mel, the diffusion
    output, the F0 / mel2ph used, and the ground truth mel.
    """
    hparams['initial_mel_source'] = source
    # the model keeps its own switch (set at construction from hparams)
    if hasattr(infer_ins, 'model') and infer_ins.model is not None:
        infer_ins.model.initial_mel_source = source
    if depth is not None:
        hparams['T_start_infer'] = 1.0 - float(depth)
        if 'K_step_infer' in hparams:
            hparams['K_step_infer'] = round(hparams['timesteps'] * float(depth))
    if sampling_steps is not None:
        hparams['sampling_steps'] = int(sampling_steps)
    param = features_to_ds_param(feat)
    batch = infer_ins.preprocess_input(param, idx=0)
    torch.manual_seed(seed)
    out = infer_ins.forward_model_with_sources(batch)
    mel_len = min(feat.length, batch['mel2ph'].shape[1])
    result: Dict[str, Optional[np.ndarray]] = {
        'aux': out.aux_out[0, :mel_len].numpy().copy() if out.aux_out is not None else None,
        'diff': out.diff_out[0, :mel_len].numpy().copy(),
        'src': out.src_out[0, :mel_len].numpy().copy() if getattr(out, 'src_out', None) is not None else None,
        'f0': batch['f0'][0, :mel_len].numpy().copy(),
        'mel2ph': batch['mel2ph'][0, :mel_len].numpy().copy(),
        'gt': feat.mel[:mel_len].copy(),
    }
    if result['src'] is None:
        # with the auxiliary source the auxiliary decoder output *is* the source
        result['src'] = result['aux']
    return result


