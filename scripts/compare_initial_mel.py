#!/usr/bin/env python3
"""A/B comparison: auxiliary decoder vs structured mel as shallow diffusion source.

For each validation utterance the same acoustic checkpoint is run twice, once
with the original DiffSinger auxiliary mel decoder as initial mel source and once
with the physically structured mel builder.  All other conditioning signals
(mel2ph, F0, energy) are fixed to the ground truth so that the comparison isolates
the initial mel source.

Reported metrics
----------------
* quality of the initial mel source itself (mel L1, harmonicity, flatness),
* quality of the final diffusion output (mel L1 / L2, harmonicity, seams),
* **harmonic survival**: how much harmonic comb contrast the shallow diffusion
  keeps from the source relative to the ground truth
  (1.0 = reached GT contrast, 0.0 = destroyed the comb),
* vocoded audio pairs (``<utt>-aux_decoder.wav`` / ``<utt>-structured.wav``) for a
  subjective listening check ("electronic / hollow / seam artifacts").

Usage::

    python scripts/compare_initial_mel.py --config configs/generated/opencpop_local.yaml \\
        --exp opencpop_structmel --ckpt 2000 --num-utts 30 --depth 0.4 --steps 8 \\
        --out-dir reports/ab_aux_vs_structured --vocode
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from utils.hparams import set_hparams, hparams  # noqa: E402

SOURCES = ('aux_decoder', 'structured')  # default; overridable with --sources


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--exp', type=str, required=True, help='experiment name (checkpoints/<exp>)')
    parser.add_argument('--ckpt', type=int, default=None, help='checkpoint step (default: latest)')
    parser.add_argument('--out-dir', type=str, default='reports/ab_aux_vs_structured')
    parser.add_argument('--num-utts', type=int, default=30)
    parser.add_argument('--sources', type=str, default='aux_decoder,structured',
                        help='comma separated initial mel sources to compare; '
                             'use "structured_tuned" together with --builder-exp to load '
                             'the formant model trained in stage 2')
    parser.add_argument('--builder-exp', type=str, default=None,
                        help='experiment name of the stage-2 (formant-only) training run')
    parser.add_argument('--builder-ckpt', type=int, default=None,
                        help='checkpoint step of --builder-exp (default: latest)')
    parser.add_argument('--depth', type=float, default=None,
                        help='shallow diffusion depth = 1 - T_start_infer (default: from config)')
    parser.add_argument('--steps', type=int, default=None, help='diffusion sampling steps')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--vocode', action='store_true', help='save vocoded audio for listening')
    parser.add_argument('--plot-count', type=int, default=4)
    return parser.parse_args(argv)


def evaluate_source(name: str, source: str, infer_ins, feats, args, mel_centers) -> List[Dict[str, float]]:
    from modules.initial_mel import metrics as M
    from utils.infer_utils import save_wav

    rows = []
    audio_dir = pathlib.Path(args.out_dir) / 'audio' / source
    if args.vocode:
        audio_dir.mkdir(parents=True, exist_ok=True)
    for idx, feat in enumerate(feats):
        import structmel_common as common

        res = common.infer_utt_with_source(
            infer_ins, feat, source,
            depth=args.depth, sampling_steps=args.steps, seed=args.seed,
        )
        gt, src, diff, f0 = res['gt'], res['src'], res['diff'], res['f0']
        row: Dict[str, float] = {
            'name': feat.name,
            'source': source,
            'src_mel_l1': M.mel_l1(src, gt),
            'src_harmonicity_db': M.harmonicity(src, f0, mel_centers),
            'src_flatness': M.mel_spectral_flatness(src),
            'diff_mel_l1': M.mel_l1(diff, gt),
            'diff_mel_l2': M.mel_l2(diff, gt),
            'diff_harmonicity_db': M.harmonicity(diff, f0, mel_centers),
            'gt_harmonicity_db': M.harmonicity(gt, f0, mel_centers),
            'diff_flatness': M.mel_spectral_flatness(diff),
            'gt_flatness': M.mel_spectral_flatness(gt),
        }
        row.update({f'diff_{k}': v for k, v in M.seam_score(diff, res['mel2ph']).items()})
        row.update(M.harmonic_preservation_after_diffusion(diff, src, gt, f0, mel_centers))
        rows.append(row)

        if args.vocode:
            wav = infer_ins.vocoder.spec2wav_torch(
                torch.from_numpy(diff).unsqueeze(0), f0=torch.from_numpy(f0).unsqueeze(0)
            ).cpu().numpy()
            save_wav(wav, audio_dir / f'{feat.name}.wav', hparams['audio_sample_rate'])

        if idx < args.plot_count:
            import structmel_common as common2
            common2.save_mel_plot(
                pathlib.Path(args.out_dir) / 'mel' / source / f'{feat.name}.png',
                gt, diff, f'{feat.name} [{source}]',
                vmin=hparams['mel_vmin'], vmax=hparams['mel_vmax'],
            )
    return rows


def main(argv=None) -> int:
    args = parse_args(argv)
    set_hparams(config=args.config, exp_name=args.exp, print_hparams=False)

    import structmel_common as common
    from modules.initial_mel import metrics as M
    from inference.ds_acoustic import DiffSingerAcousticInfer
    from modules.pe import get_pitch_extractor

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    phoneme_dictionary = common.load_phoneme_dictionary_cached()
    raw_dir = common.dataset_raw_dir()
    metadata = common.read_raw_metadata(raw_dir)
    names = common.valid_names()[:args.num_utts]
    print(f'| A/B over {len(names)} validation utterances | exp={args.exp} | ckpt={args.ckpt}')

    pitch_extractor = get_pitch_extractor(hparams['pe'], hparams['pe_ckpt'], device=device)
    feats = [
        common.extract_utterance(n, raw_dir, metadata, phoneme_dictionary, device, pitch_extractor)
        for n in names
    ]

    infer_ins = DiffSingerAcousticInfer(load_vocoder=args.vocode, ckpt_steps=args.ckpt)
    builder_state = None
    if args.builder_exp:
        from utils import get_latest_checkpoint_path
        candidate = None
        if args.builder_ckpt is not None:
            p = pathlib.Path('checkpoints') / args.builder_exp / f'model_ckpt_steps_{args.builder_ckpt}.ckpt'
            candidate = p if p.exists() else None
        if candidate is None:
            candidate = get_latest_checkpoint_path(pathlib.Path('checkpoints') / args.builder_exp)
        if candidate is None:
            raise FileNotFoundError(f'no checkpoint for experiment {args.builder_exp}')
        payload = torch.load(candidate, map_location='cpu', weights_only=False)['state_dict']
        prefix = 'model.structured_mel_builder.'
        builder_state = {k[len(prefix):]: v for k, v in payload.items() if k.startswith(prefix)}
        print(f'| tuned structured mel builder: {candidate} ({len(builder_state)} tensors)')
    mel_centers = infer_ins.model.structured_mel_builder.mel.mel_center_freqs().numpy() \
        if infer_ins.model.structured_mel_builder is not None else None
    if mel_centers is None:
        from modules.initial_mel.mel_basis import MelProjection
        mel_centers = MelProjection(
            sample_rate=hparams['audio_sample_rate'], n_fft=hparams['fft_size'],
            win_size=hparams['win_size'], hop_size=hparams['hop_size'],
            n_mels=hparams['audio_num_mel_bins'], fmin=hparams['fmin'], fmax=hparams['fmax'],
        ).mel_center_freqs().numpy()

    all_rows: List[Dict[str, float]] = []
    summary: Dict[str, Dict[str, float]] = {}
    sources = [s.strip() for s in args.sources.split(',') if s.strip()]
    for source in sources:
        print(f'| running initial mel source: {source}')
        model_source = 'structured' if source.startswith('structured') else source
        if source == 'structured_tuned':
            if builder_state is None:
                raise ValueError('--sources structured_tuned requires --builder-exp')
            infer_ins.model.structured_mel_builder.load_state_dict(builder_state, strict=True)
        rows = evaluate_source(source, model_source, infer_ins, feats, args, mel_centers)
        all_rows.extend(rows)
        summary[source] = M.summarize(rows)

    with open(out_dir / 'per_utterance.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    common.write_json(out_dir / 'summary.json', {
        'config': args.config,
        'exp': args.exp,
        'ckpt': args.ckpt,
        'depth': args.depth if args.depth is not None else 1 - hparams.get('T_start_infer', hparams.get('T_start', 0.4)),
        'sampling_steps': args.steps if args.steps is not None else hparams.get('sampling_steps'),
        'num_utts': len(feats),
        'sources': summary,
    })

    print('\n===== A/B: initial mel source =====')
    keys = [
        ('src mel L1', 'src_mel_l1'), ('src harmonicity (dB)', 'src_harmonicity_db'),
        ('src flatness', 'src_flatness'), ('diff mel L1', 'diff_mel_l1'),
        ('diff mel L2', 'diff_mel_l2'), ('diff harmonicity (dB)', 'diff_harmonicity_db'),
        ('gt harmonicity (dB)', 'gt_harmonicity_db'), ('harmonic survival', 'harmonic_survival'),
        ('diff flatness', 'diff_flatness'), ('gt flatness', 'gt_flatness'),
        ('seam step', 'diff_seam_step'), ('seam max', 'diff_seam_max'),
    ]
    present = [k for k in summary]
    header = f'{"metric":32s}' + ''.join(f'{name:>18s}' for name in present)
    print(header)
    print('-' * len(header))
    for label, key in keys:
        values = ''.join(f'{summary[name].get(key, float("nan")):18.4f}' for name in present)
        print(f'{label:32s}{values}')
    print(f'\n| report: {out_dir / "summary.json"}')
    if args.vocode:
        print(f'| audio:  {out_dir / "audio"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
