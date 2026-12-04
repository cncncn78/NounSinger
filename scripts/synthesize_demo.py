#!/usr/bin/env python3
"""Synthesize a small listening demo for the structured mel initial source.

For a few validation utterances the acoustic model is run with every initial mel
source and the resulting mel spectrograms are vocoded with NSF-HiFiGAN.  The
utterances are concatenated (with a short pause) so that one file per source can
be listened to directly; a ground-truth mel reference is included as well.

Usage::

    python scripts/synthesize_demo.py --config configs/generated/opencpop_local.yaml \
        --exp opencpop_structmel_cpu --ckpt 2000 --num-utts 3 --steps 16 --depth 0.4 \
        --sources gt,aux_decoder,structured,structured_tuned \
        --builder-exp structmel_stage2_cpu --builder-ckpt 200 \
        --out-dir reports/listen_demo
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from utils.hparams import set_hparams, hparams  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--exp', type=str, default=None, help='acoustic model experiment (needs a checkpoint)')
    parser.add_argument('--ckpt', type=int, default=None)
    parser.add_argument('--num-utts', type=int, default=3)
    parser.add_argument('--steps', type=int, default=16, help='diffusion sampling steps')
    parser.add_argument('--depth', type=float, default=0.4, help='shallow diffusion depth = 1 - T_start_infer')
    parser.add_argument('--sources', type=str, default='gt,aux_decoder,structured,structured_tuned')
    parser.add_argument('--builder-exp', type=str, default=None, help='stage-2 experiment with the tuned formant model')
    parser.add_argument('--builder-ckpt', type=int, default=None)
    parser.add_argument('--out-dir', type=str, default='reports/listen_demo')
    parser.add_argument('--gap', type=float, default=0.35, help='silence between utterances (seconds)')
    parser.add_argument('--seed', type=int, default=1234)
    return parser.parse_args(argv)


def write_wav(path: pathlib.Path, waveform: np.ndarray, sample_rate: int, peak: float = 0.97) -> None:
    """Write a float waveform as 16-bit PCM, clipping instead of wrapping."""
    from scipy.io import wavfile

    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
    max_abs = float(np.abs(waveform).max())
    if max_abs > 1e-6:
        waveform = waveform / max_abs * peak
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, (waveform * 32767.0).astype(np.int16))


def main(argv=None) -> int:
    args = parse_args(argv)
    set_hparams(config=args.config, exp_name=args.exp, print_hparams=False)

    import structmel_common as common
    from inference.ds_acoustic import DiffSingerAcousticInfer
    from modules.pe import get_pitch_extractor

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sample_rate = int(hparams['audio_sample_rate'])

    phoneme_dictionary = common.load_phoneme_dictionary_cached()
    raw_dir = common.dataset_raw_dir()
    metadata = common.read_raw_metadata(raw_dir)
    names = common.valid_names()[:args.num_utts]
    print(f'| utterances: {", ".join(names)}')

    pitch_extractor = get_pitch_extractor(hparams['pe'], hparams['pe_ckpt'], device=device)
    feats = [
        common.extract_utterance(n, raw_dir, metadata, phoneme_dictionary, device, pitch_extractor)
        for n in names
    ]

    infer_ins = DiffSingerAcousticInfer(load_vocoder=True, ckpt_steps=args.ckpt)
    vocoder = infer_ins.vocoder
    gap = np.zeros(int(args.gap * sample_rate), dtype=np.float32)

    # optional stage-2 tuned formant model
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

    sources = [s.strip() for s in args.sources.split(',') if s.strip()]
    builder = getattr(infer_ins.model, 'structured_mel_builder', None)
    saved_builder_state = None
    if builder is not None:
        saved_builder_state = {
            name: tensor.detach().clone() for name, tensor in builder.state_dict().items()
        }
    for source in sources:
        if source == 'gt':
            collector = []
            for feat in feats:
                mel = torch.from_numpy(feat.mel).unsqueeze(0)
                f0 = feat.f0[:, :feat.length]
                waveform = vocoder.spec2wav_torch(mel, f0=f0).cpu().numpy()
                write_wav(out_dir / 'single' / f'{source}-{feat.name}.wav', waveform, sample_rate)
                collector.append(waveform)
                collector.append(gap)
            write_wav(out_dir / f'{source}.wav', np.concatenate(collector), sample_rate)
            print(f'| {source}: vocoded ground truth mel')
            continue

        model_source = 'structured' if source.startswith('structured') else source
        if source == 'structured_tuned':
            if builder_state is None:
                raise ValueError('--sources structured_tuned requires --builder-exp')
            builder.load_state_dict(builder_state, strict=True)
        elif source == 'structured' and saved_builder_state is not None:
            # always restore the checkpoint's own (stage-1) formant model
            builder.load_state_dict(saved_builder_state, strict=True)

        collector = []
        for feat in feats:
            res = common.infer_utt_with_source(
                infer_ins, feat, model_source,
                depth=args.depth, sampling_steps=args.steps, seed=args.seed,
            )
            diff = res['diff']
            f0 = res['f0']
            waveform = vocoder.spec2wav_torch(
                torch.from_numpy(diff).unsqueeze(0), f0=torch.from_numpy(f0).unsqueeze(0)
            ).cpu().numpy()
            write_wav(out_dir / 'single' / f'{source}-{feat.name}.wav', waveform, sample_rate)
            collector.append(waveform)
            collector.append(gap)
        write_wav(out_dir / f'{source}.wav', np.concatenate(collector), sample_rate)
        print(f'| {source}: synthesized {len(feats)} utterances '
              f'(depth={args.depth}, steps={args.steps})')

    print(f'| audio written to {out_dir.resolve()}')
    print('| files:', ', '.join(f'{s}.wav' for s in sources))
    return 0


if __name__ == '__main__':
    sys.exit(main())
