#!/usr/bin/env python3
"""Shallow diffusion step (k / depth) grid search for the initial mel sources.

The structured mel source has a different error profile than the auxiliary mel
decoder, so the optimal shallow diffusion depth ``k`` (in DiffSinger v2.x:
``depth = 1 - T_start_infer``, ``K_step_infer = depth * timesteps``) has to be
re-calibrated.  This script sweeps a grid of depths (and optionally diffusion
sampling steps) for every initial mel source, evaluates objective metrics on the
validation set and writes a recommended configuration overlay.

The recommendation uses the lowest mel L1 of the final diffusion output, and
additionally reports the shallowest depth whose L1 is within ``--tolerance`` of
the best one (the "knee", i.e. the cheapest inference that keeps the quality).

Usage::

    python scripts/sweep_shallow_steps.py --config configs/generated/opencpop_local.yaml \\
        --exp opencpop_structmel --ckpt 2000 --num-utts 12 \\
        --depth-grid 0.1,0.2,0.3,0.4,0.5,0.6 --steps-grid 8 \\
        --out-dir reports/k_sweep --vocode
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from utils.hparams import set_hparams, hparams  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--exp', type=str, required=True)
    parser.add_argument('--ckpt', type=int, default=None)
    parser.add_argument('--out-dir', type=str, default='reports/k_sweep')
    parser.add_argument('--num-utts', type=int, default=12)
    parser.add_argument('--sources', type=str, default='aux_decoder,structured')
    parser.add_argument('--depth-grid', type=str, default='0.1,0.2,0.3,0.4,0.5',
                        help='comma separated shallow diffusion depths (= 1 - T_start_infer)')
    parser.add_argument('--steps-grid', type=str, default='8',
                        help='comma separated diffusion sampling steps')
    parser.add_argument('--tolerance', type=float, default=0.03,
                        help='relative L1 tolerance used to pick the cheapest depth')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--vocode', action='store_true')
    parser.add_argument('--audio-utts', type=int, default=2)
    return parser.parse_args(argv)


def parse_float_list(text: str) -> List[float]:
    return [float(x) for x in text.split(',') if x.strip()]


def main(argv=None) -> int:
    args = parse_args(argv)
    set_hparams(config=args.config, exp_name=args.exp, print_hparams=False)

    import structmel_common as common
    from modules.initial_mel import metrics as M
    from inference.ds_acoustic import DiffSingerAcousticInfer
    from modules.pe import get_pitch_extractor
    from utils.infer_utils import save_wav

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    phoneme_dictionary = common.load_phoneme_dictionary_cached()
    raw_dir = common.dataset_raw_dir()
    metadata = common.read_raw_metadata(raw_dir)
    names = common.valid_names()[:args.num_utts]
    sources = [s.strip() for s in args.sources.split(',') if s.strip()]
    depths = parse_float_list(args.depth_grid)
    steps_grid = [int(x) for x in parse_float_list(args.steps_grid)]

    max_depth = 1.0 - float(hparams.get('T_start', 0.4))
    depths = [d for d in depths if 0.0 < d <= max_depth + 1e-6]
    if not depths:
        depths = [round(max_depth * f, 3) for f in (0.25, 0.5, 0.75, 1.0)]
    print(f'| sources={sources} depths={depths} sampling_steps={steps_grid} '
          f'(max depth allowed by T_start={max_depth:.2f})')

    pitch_extractor = get_pitch_extractor(hparams['pe'], hparams['pe_ckpt'], device=device)
    feats = [
        common.extract_utterance(n, raw_dir, metadata, phoneme_dictionary, device, pitch_extractor)
        for n in names
    ]
    infer_ins = DiffSingerAcousticInfer(load_vocoder=args.vocode, ckpt_steps=args.ckpt)
    builder = infer_ins.model.structured_mel_builder
    from modules.initial_mel.mel_basis import MelProjection
    if builder is not None:
        mel_centers = builder.mel.mel_center_freqs().numpy()
    else:
        mel_centers = MelProjection(
            sample_rate=hparams['audio_sample_rate'], n_fft=hparams['fft_size'],
            win_size=hparams['win_size'], hop_size=hparams['hop_size'],
            n_mels=hparams['audio_num_mel_bins'], fmin=hparams['fmin'], fmax=hparams['fmax'],
        ).mel_center_freqs().numpy()

    rows: List[Dict[str, float]] = []
    total = len(sources) * len(depths) * len(steps_grid)
    done = 0
    for source in sources:
        for depth in depths:
            for sampling_steps in steps_grid:
                done += 1
                print(f'| [{done}/{total}] source={source} depth={depth:.2f} steps={sampling_steps}')
                utt_rows = []
                for idx, feat in enumerate(feats):
                    res = common.infer_utt_with_source(
                        infer_ins, feat, source, depth=depth,
                        sampling_steps=sampling_steps, seed=args.seed,
                    )
                    gt, src, diff, f0, mel2ph = (
                        res['gt'], res['src'], res['diff'], res['f0'], res['mel2ph'])
                    row = {
                        'source': source,
                        'depth': depth,
                        'sampling_steps': float(sampling_steps),
                        'name': feat.name,
                        'diff_mel_l1': M.mel_l1(diff, gt),
                        'diff_mel_l2': M.mel_l2(diff, gt),
                        'diff_harmonicity_db': M.harmonicity(diff, f0, mel_centers),
                        'gt_harmonicity_db': M.harmonicity(gt, f0, mel_centers),
                        'diff_flatness': M.mel_spectral_flatness(diff),
                        'gt_flatness': M.mel_spectral_flatness(gt),
                    }
                    row.update(M.harmonic_preservation_after_diffusion(diff, src, gt, f0, mel_centers))
                    row.update({f'seam_{k}': v for k, v in M.seam_score(diff, mel2ph).items()})
                    utt_rows.append(row)

                    if args.vocode and idx < args.audio_utts:
                        audio_dir = out_dir / 'audio' / source / f'depth{depth:.2f}_steps{sampling_steps}'
                        audio_dir.mkdir(parents=True, exist_ok=True)
                        wav = infer_ins.vocoder.spec2wav_torch(
                            torch.from_numpy(diff).unsqueeze(0),
                            f0=torch.from_numpy(f0).unsqueeze(0)
                        ).cpu().numpy()
                        save_wav(wav, audio_dir / f'{feat.name}.wav', hparams['audio_sample_rate'])

                agg = M.summarize(utt_rows)
                agg.update({'source': source, 'depth': depth, 'sampling_steps': sampling_steps})
                rows.append(agg)

    with open(out_dir / 'grid.csv', 'w', encoding='utf-8', newline='') as f:
        fieldnames = sorted({k for row in rows for k in row})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    recommendations = {}
    best_by_source = {}
    for source in sources:
        source_rows = [r for r in rows if r['source'] == source]
        source_rows.sort(key=lambda r: r['diff_mel_l1'])
        best = source_rows[0]
        threshold = best['diff_mel_l1'] * (1.0 + args.tolerance)
        knee = min((r for r in source_rows if r['diff_mel_l1'] <= threshold),
                   key=lambda r: (r['depth'], r['sampling_steps']))
        best_by_source[source] = source_rows
        recommendations[source] = {
            'best_depth': best['depth'],
            'best_sampling_steps': best['sampling_steps'],
            'best_mel_l1': best['diff_mel_l1'],
            'best_harmonicity_db': best['diff_harmonicity_db'],
            'best_harmonic_survival': best.get('harmonic_survival'),
            'knee_depth': knee['depth'],
            'knee_sampling_steps': knee['sampling_steps'],
            'knee_mel_l1': knee['diff_mel_l1'],
        }

    # recommended configuration overlay (YAML)
    overlay_lines = [
        '# Auto-generated by scripts/sweep_shallow_steps.py',
        f'# experiment: {args.exp}  checkpoint: {args.ckpt}',
        f'# validation utterances: {len(feats)}',
        '',
    ]
    for source, rec in recommendations.items():
        overlay_lines += [
            f'# --- initial_mel_source: {source} ---',
            f'# best depth {rec["best_depth"]:.2f} (sampling_steps {rec["best_sampling_steps"]}), '
            f'mel L1 {rec["best_mel_l1"]:.3f}, harmonicity {rec["best_harmonicity_db"]:.2f} dB',
        ]
    best_source = min(recommendations, key=lambda s: recommendations[s]['best_mel_l1'])
    rec = recommendations[best_source]
    overlay_lines += [
        '',
        f'initial_mel_source: {best_source}',
        f'T_start_infer: {1.0 - rec["knee_depth"]:.3f}',
        f'K_step_infer: {round(hparams["timesteps"] * rec["knee_depth"])}',
        f'sampling_steps: {rec["knee_sampling_steps"]}',
    ]
    (out_dir / 'recommended_overlay.yaml').write_text('\n'.join(overlay_lines) + '\n', encoding='utf-8')

    report = {
        'config': args.config,
        'exp': args.exp,
        'ckpt': args.ckpt,
        'num_utts': len(feats),
        'depth_grid': depths,
        'sampling_steps_grid': steps_grid,
        'max_depth': max_depth,
        'recommendations': recommendations,
        'grid': [{k: v for k, v in row.items()} for row in rows],
    }
    common.write_json(out_dir / 'report.json', report)

    # markdown table
    md = ['# Shallow diffusion step sweep', '',
          f'- experiment: `{args.exp}`, checkpoint: `{args.ckpt}`, utterances: {len(feats)}',
          f'- depth = 1 - T_start_infer, sampling steps = Euler steps', '']
    for source in sources:
        md += [f'## {source}', '',
               '| depth | steps | mel L1 | mel L2 | harmonicity (dB) | harmonic survival | seam step |',
               '|---|---|---|---|---|---|---|']
        for row in sorted(best_by_source[source], key=lambda r: (r['depth'], r['sampling_steps'])):
            md.append('| {:.2f} | {} | {:.3f} | {:.3f} | {:.2f} | {:.3f} | {:.3f} |'.format(
                row['depth'], int(row['sampling_steps']), row['diff_mel_l1'], row['diff_mel_l2'],
                row['diff_harmonicity_db'], row.get('harmonic_survival', float('nan')),
                row.get('seam_seam_step', float('nan')),
            ))
        md.append('')
    md += ['## Recommendation', '',
           f'- best initial mel source: **{best_source}**',
           f'- depth (knee): {rec["knee_depth"]:.2f} -> `T_start_infer = {1 - rec["knee_depth"]:.3f}`, '
           f'`K_step_infer = {round(hparams["timesteps"] * rec["knee_depth"])}`',
           f'- sampling steps: {rec["knee_sampling_steps"]}', '',
           f'See `recommended_overlay.yaml` and `report.json`.']
    (out_dir / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')

    print('\n===== k / depth sweep =====')
    for source in sources:
        print(f'\n[{source}]')
        print(f'{"depth":>6s} {"steps":>6s} {"mel L1":>8s} {"mel L2":>8s} {"harm dB":>8s} '
              f'{"survival":>9s} {"seam":>7s}')
        for row in sorted(best_by_source[source], key=lambda r: (r['depth'], r['sampling_steps'])):
            print(f'{row["depth"]:6.2f} {int(row["sampling_steps"]):6d} {row["diff_mel_l1"]:8.3f} '
                  f'{row["diff_mel_l2"]:8.3f} {row["diff_harmonicity_db"]:8.2f} '
                  f'{row.get("harmonic_survival", float("nan")):9.3f} '
                  f'{row.get("seam_seam_step", float("nan")):7.3f}')
    print(f'\n| best source: {best_source} | knee depth: {rec["knee_depth"]:.2f} '
          f'| sampling steps: {rec["knee_sampling_steps"]}')
    print(f'| report: {out_dir / "report.md"}')
    print(f'| overlay: {out_dir / "recommended_overlay.yaml"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
