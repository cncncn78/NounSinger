#!/usr/bin/env python3
"""Evaluate the structured mel builder against ground truth mel on a real dataset.

This is the **builder level** validation (no diffusion model involved): the
structured mel is constructed from the ground truth F0 / energy / durations and
compared to the ground truth mel of the same utterance.

Reported metrics
----------------
* mel L1 / L2 and per-band L1 (low / mid / high-mid / high),
* global level bias and the corresponding recommended ``output_gain_db``,
* harmonic peak alignment with ``n * F0`` (mean error in mel bins + hit rate),
* harmonic-to-valley contrast (harmonicity, dB) of structured mel vs GT,
* spectral flatness (a "hollow / electronic" proxy),
* frame energy continuity (boundary smoothness statistics).

It can also extract a DiffSinger-consistent noise spectral template from the
unvoiced frames of the dataset and (optionally) vocode both the ground truth and
the structured mel with NSF-HiFiGAN for a listening check.

Usage::

    python scripts/eval_structmel.py --config configs/generated/opencpop_local.yaml \\
        --out-dir reports/structmel_eval --num-utts 100 --plot-count 8 --vocode
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from utils.hparams import set_hparams, hparams  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=str, required=True, help='experiment config (binarized dataset config)')
    parser.add_argument('--out-dir', type=str, default='reports/structmel_eval')
    parser.add_argument('--num-utts', type=int, default=100, help='number of validation utterances (0 = all)')
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--plot-count', type=int, default=6)
    parser.add_argument('--vocode', action='store_true', help='vocode GT and structured mel with NSF-HiFiGAN')
    parser.add_argument('--extract-noise-template', type=str, default=None,
                        help='extract a noise spectral template from the dataset and save it here (*.npy)')
    parser.add_argument('--noise-template', type=str, default=None,
                        help='use this noise template for the builder (overrides the config)')
    parser.add_argument('--hparams', type=str, default='', help='comma separated config overrides')
    parser.add_argument('--exp', type=str, default=None,
                        help='experiment name: load the trained formant model from its checkpoints')
    parser.add_argument('--ckpt', type=int, default=None,
                        help='checkpoint step of --exp (default: latest)')
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    set_hparams(config=args.config, hparams_str=args.hparams, print_hparams=False)

    import structmel_common as common
    from modules.initial_mel import build_structured_mel_builder
    from modules.initial_mel import metrics as M
    from modules.pe import get_pitch_extractor

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    phoneme_dictionary = common.load_phoneme_dictionary_cached()
    raw_dir = common.dataset_raw_dir()
    metadata = common.read_raw_metadata(raw_dir)
    names = common.valid_names()
    if args.num_utts and args.num_utts > 0:
        names = names[:args.num_utts]
    print(f'| dataset: {raw_dir} | validation utterances: {len(names)}')

    builder = build_structured_mel_builder(phoneme_dictionary, hparams['audio_num_mel_bins'], hparams)
    if args.exp:
        # load the trained formant envelope model (stage-2 / structured training)
        from utils import get_latest_checkpoint_path
        from utils.hparams import hparams as _hp
        ckpt_path = None
        if args.ckpt is not None:
            candidate = pathlib.Path('checkpoints') / args.exp / f'model_ckpt_steps_{args.ckpt}.ckpt'
            ckpt_path = candidate if candidate.exists() else None
        if ckpt_path is None:
            ckpt_path = get_latest_checkpoint_path(pathlib.Path('checkpoints') / args.exp)
        if ckpt_path is None:
            raise FileNotFoundError(f'no checkpoint found for experiment {args.exp}')
        payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state_dict']
        prefix = 'model.structured_mel_builder.'
        builder_state = {k[len(prefix):]: v for k, v in payload.items() if k.startswith(prefix)}
        missing, unexpected = builder.load_state_dict(builder_state, strict=False)
        print(f'| loaded structured mel builder from {ckpt_path} '
              f'({len(builder_state)} tensors, missing={len(missing)}, unexpected={len(unexpected)})')
    builder.eval()
    mel_centers = builder.mel.mel_center_freqs().numpy()

    pitch_extractor = get_pitch_extractor(hparams['pe'], hparams['pe_ckpt'], device=device)

    print('| extracting ground truth features ...')
    features_list = []
    for i, name in enumerate(names):
        features_list.append(common.extract_utterance(
            name, raw_dir, metadata, phoneme_dictionary, device, pitch_extractor=pitch_extractor
        ))
        if (i + 1) % 20 == 0 or i + 1 == len(names):
            print(f'  {i + 1}/{len(names)}')

    # optional: extract a noise template from the dataset and feed it to the noise branch
    template_path = args.noise_template
    if args.extract_noise_template:
        template = common.build_noise_template(features_list, builder.mel.n_freqs, mel_centers)
        template_out = pathlib.Path(args.extract_noise_template)
        template_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(template_out, template)
        template_path = str(template_out)
        print(f'| noise template saved to {template_out} (range {template.min():.1f}..{template.max():.1f} dB)')
    if template_path:
        import numpy as np2
        arr = np2.load(template_path).astype(np.float32)
        arr = arr - arr.max()
        builder.noise.register_buffer('template_db', torch.from_numpy(np.clip(arr, -60.0, 0.0)))

    # try to load the vocoder for a listening check
    vocoder = None
    if args.vocode:
        try:
            from modules.vocoders.registry import VOCODERS
            vocoder = VOCODERS[hparams['vocoder']]()
            print(f'| vocoder loaded: {hparams["vocoder"]}')
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f'| WARNING could not load the vocoder, skipping audio export: {exc}')

    rows: List[Dict[str, float]] = []
    started = time.time()
    for idx, feat in enumerate(features_list):
        out = common.run_builder(builder, feat, seed=args.seed)
        mel_struct = out['mel'][0].numpy()
        mel_gt = feat.mel[:mel_struct.shape[0]]
        f0 = feat.f0[0].numpy()
        row: Dict[str, float] = {
            'name': feat.name,
            'frames': float(mel_struct.shape[0]),
            'mel_l1': M.mel_l1(mel_struct, mel_gt),
            'mel_l2': M.mel_l2(mel_struct, mel_gt),
            'bias': float((mel_struct - mel_gt).mean()),
            'envelope_corr': M.envelope_correlation(mel_struct, mel_gt),
            'flatness_struct': M.mel_spectral_flatness(mel_struct),
            'flatness_gt': M.mel_spectral_flatness(mel_gt),
            'harmonicity_struct_db': M.harmonicity(mel_struct, f0, mel_centers),
            'harmonicity_gt_db': M.harmonicity(mel_gt, f0, mel_centers),
        }
        row.update(M.band_l1(mel_struct, mel_gt))
        cont = M.energy_continuity(mel_struct, edge_frames=int(builder.cfg.get('postprocess.edge_fade_frames')))
        row.update({f'struct_{k}': v for k, v in cont.items()})
        cont_gt = M.energy_continuity(mel_gt, edge_frames=int(builder.cfg.get('postprocess.edge_fade_frames')))
        row.update({f'gt_{k}': v for k, v in cont_gt.items()})
        align = M.harmonic_peak_alignment(mel_struct, f0, mel_centers)
        row.update({f'align_{k}': v for k, v in align.items()})
        align_gt = M.harmonic_peak_alignment(mel_gt, f0, mel_centers)
        row.update({f'align_gt_{k}': v for k, v in align_gt.items()})
        rows.append(row)

        if idx < args.plot_count:
            common.save_mel_plot(
                out_dir / 'mel' / f'{feat.name}.png', mel_gt, mel_struct, feat.name,
                vmin=hparams['mel_vmin'], vmax=hparams['mel_vmax'],
            )
            common.save_curve_plot(
                out_dir / 'curves' / f'{feat.name}.png', f'{feat.name}: frame energy',
                gt=mel_gt.mean(axis=-1), struct=mel_struct.mean(axis=-1),
            )
            if vocoder is not None:
                audio_dir = out_dir / 'audio'
                audio_dir.mkdir(parents=True, exist_ok=True)
                f0_t = feat.f0[:, :mel_struct.shape[0]]
                for label, spec in (('gt', mel_gt), ('struct', mel_struct)):
                    wav = vocoder.spec2wav_torch(
                        torch.from_numpy(spec).unsqueeze(0), f0=f0_t
                    ).cpu().numpy()
                    from utils.infer_utils import save_wav
                    save_wav(wav, audio_dir / f'{feat.name}-{label}.wav', hparams['audio_sample_rate'])

    summary = M.summarize(rows)
    # medians are more robust than means for a few metrics (e.g. envelope
    # correlation can be dominated by a single unvoiced-heavy utterance)
    for key in ('mel_l1', 'envelope_corr', 'harmonicity_struct_db', 'harmonicity_gt_db',
                'flatness_struct', 'flatness_gt'):
        values = [row[key] for row in rows if key in row]
        if values:
            summary[f'{key}_median'] = float(np.median(values))
    summary['num_utterances'] = len(rows)
    summary['seconds'] = time.time() - started
    summary['initial_mel_source'] = str(hparams.get('initial_mel_source'))
    summary['noise_template'] = template_path
    recommended_gain = -8.6858896 * summary.get('bias', 0.0) if 'bias' in summary else 0.0
    summary['recommended_output_gain_db'] = float(recommended_gain)

    common.write_json(out_dir / 'summary.json', summary)
    with open(out_dir / 'per_utterance.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print('\n===== Structured mel builder evaluation =====')
    print(f'utterances: {len(rows)}  frames: {int(summary.get("frames", 0))}  '
          f'time: {summary["seconds"]:.1f}s')
    print(f'mel L1={summary["mel_l1"]:.3f}  L2={summary["mel_l2"]:.3f}  bias={summary["bias"]:+.2f} '
          f'(=> recommended output_gain_db={recommended_gain:+.1f})')
    print('band L1: low=%.3f mid=%.3f highmid=%.3f high=%.3f'
          % (summary['low'], summary['mid'], summary['highmid'], summary['high']))
    print('band bias: low=%+.2f mid=%+.2f highmid=%+.2f high=%+.2f'
          % (summary['low_bias'], summary['mid_bias'], summary['highmid_bias'], summary['high_bias']))
    print('envelope correlation: mean %.3f  median %.3f' % (
        summary['envelope_corr'], summary['envelope_corr_median']))
    print('mel L1: mean %.3f  median %.3f' % (summary['mel_l1'], summary['mel_l1_median']))
    print('harmonicity: struct %.2f dB vs gt %.2f dB' % (
        summary['harmonicity_struct_db'], summary['harmonicity_gt_db']))
    print('harmonic alignment: error %.2f bins, hit rate %.3f (gt: %.2f / %.3f)' % (
        summary['align_error_bins'], summary['align_hit_rate'],
        summary['align_gt_error_bins'], summary['align_gt_hit_rate']))
    print('spectral flatness: struct %.4f vs gt %.4f' % (
        summary['flatness_struct'], summary['flatness_gt']))
    print('frame energy continuity: struct max %.2f p95 %.2f | gt max %.2f p95 %.2f' % (
        summary['struct_max_step'], summary['struct_p95_step'],
        summary['gt_max_step'], summary['gt_p95_step']))
    print(f'| report: {out_dir / "summary.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())


