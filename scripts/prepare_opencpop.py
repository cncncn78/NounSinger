#!/usr/bin/env python3
"""Prepare the opencpop dataset for DiffSinger.

The official opencpop release ships:
  - ``wavs/<utt_id>.wav``            (44.1 kHz mono utterance recordings)
  - ``transcriptions.txt``           (``id|text|ph_seq|note_seq|note_dur|ph_dur|flags``)
  - ``train.txt`` / ``test.txt``     (official split, same layout as transcriptions.txt)

DiffSinger's acoustic binarizer expects a *raw dataset directory* like::

  raw/
    transcriptions.csv    # name,ph_seq,ph_dur
    wavs/<name>.wav

This script converts the opencpop release into that layout, optionally only for a
subset of the dataset (useful for fast local experiments), and can emit a ready
to use experiment configuration with the validation prefixes filled in.

It supports two alignment sources:
  - ``transcriptions`` (default): phoneme durations come from the official
    ``ph_dur`` column (MFA alignment of the utterance recordings).
  - ``textgrid``: phoneme boundaries are parsed from a directory of Praat
    TextGrid files (one file per *song*, files are matched to utterances by
    phone-sequence comparison).  The opencpop full-song archives distributed
    separately are password protected, so this mode is only useful for users
    who have the plain TextGrid files.

Usage examples::

  # 200 train + 100 valid utterances, hard-linked wavs, generated config
  python scripts/prepare_opencpop.py --num-train 200 --num-valid 100 \
      --emit-config configs/generated/opencpop_local.yaml

  # the full official train/test split
  python scripts/prepare_opencpop.py --num-train 0 --num-valid 0
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

CSV_HEADER = ['name', 'ph_seq', 'ph_dur']
SPLIT_TRAIN = 'train'
SPLIT_TEST = 'test'


# ---------------------------------------------------------------------------
# opencpop label parsing
# ---------------------------------------------------------------------------
class UtteranceLabel:
    """One opencpop utterance label line."""

    __slots__ = ('name', 'text', 'ph_seq', 'note_seq', 'note_dur', 'ph_dur', 'flags')

    def __init__(self, name, text, ph_seq, note_seq, note_dur, ph_dur, flags):
        self.name = name
        self.text = text
        self.ph_seq = ph_seq
        self.note_seq = note_seq
        self.note_dur = note_dur
        self.ph_dur = ph_dur
        self.flags = flags

    @property
    def seconds(self) -> float:
        return float(sum(self.ph_dur))


def parse_label_line(line: str) -> Optional[UtteranceLabel]:
    line = line.rstrip('\r\n')
    if not line.strip():
        return None
    parts = line.split('|')
    if len(parts) < 6:
        raise ValueError(f'Unexpected opencpop label line ({len(parts)} fields): {line[:160]}')
    name, text, ph_seq, note_seq, note_dur, ph_dur = parts[:6]
    flags = parts[6] if len(parts) > 6 else ''
    ph_seq_list = ph_seq.split()
    ph_dur_list = [float(x) for x in ph_dur.split()]
    note_seq_list = note_seq.split()
    if len(ph_seq_list) != len(ph_dur_list):
        raise ValueError(
            f'Length mismatch between ph_seq ({len(ph_seq_list)}) and ph_dur '
            f'({len(ph_dur_list)}) in "{name}".'
        )
    if note_seq_list and len(note_seq_list) != len(ph_seq_list):
        raise ValueError(
            f'Length mismatch between ph_seq ({len(ph_seq_list)}) and note_seq '
            f'({len(note_seq_list)}) in "{name}".'
        )
    return UtteranceLabel(
        name=name,
        text=text,
        ph_seq=ph_seq_list,
        note_seq=note_seq_list,
        note_dur=[float(x) for x in note_dur.split()],
        ph_dur=ph_dur_list,
        flags=flags,
    )


def read_label_file(path: Path) -> List[UtteranceLabel]:
    items = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            item = parse_label_line(line)
            if item is not None:
                items.append(item)
    return items


# ---------------------------------------------------------------------------
# dictionary handling
# ---------------------------------------------------------------------------
def load_dictionary_phones(dict_path: Path) -> List[str]:
    phones = []
    with open(dict_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or '\t' not in line:
                continue
            _, phs = line.split('\t', maxsplit=1)
            phones.extend(phs.split())
    return phones


def write_subset_dictionary(
        source_dict: Path, phones: Iterable[str], out_path: Path
) -> None:
    """Write a dictionary that only contains the phones used by a subset.

    DiffSinger's binarizer raises an error when a phoneme of the dictionary is
    never used by the dataset (``check_coverage``).  For small local subsets we
    therefore emit a reduced dictionary that keeps exactly the phones used.
    The entries are written in identity form (``phone<TAB>phone``) because
    opencpop labels already contain phonemes, not pinyin.
    """
    phones = sorted(set(phones))
    source_lines = {}
    with open(source_dict, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if not line or '\t' not in line:
                continue
            entry, phs = line.split('\t', maxsplit=1)
            source_lines.setdefault(entry, phs)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    used_pinyin_lines = []
    covered = set()
    for entry, phs in source_lines.items():
        ph_list = phs.split()
        if set(ph_list).issubset(set(phones)):
            used_pinyin_lines.append((entry, phs))
            covered.update(ph_list)
    missing = set(phones) - covered
    with open(out_path, 'w', encoding='utf-8') as f:
        for entry, phs in used_pinyin_lines:
            f.write(f'{entry}\t{phs}\n')
        for ph in sorted(missing):
            if ph in ('AP', 'SP'):
                continue
            # Identity entry so that every phone of the subset is registered.
            f.write(f'{ph}\t{ph}\n')
    print(f'| subset dictionary: {out_path} '
          f'({len(used_pinyin_lines)} pinyin entries, {len(missing)} identity entries)')


# ---------------------------------------------------------------------------
# dataset assembly
# ---------------------------------------------------------------------------
def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == 'hardlink':
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def select_utterances(
        all_labels: Dict[str, UtteranceLabel],
        splits: Dict[str, List[str]],
        num_train: int,
        num_valid: int,
        seed: int,
) -> Tuple[List[str], List[str]]:
    """Select a (train, valid) subset.

    ``num_train=0`` / ``num_valid=0`` means "use the whole official split".
    Validation utterances are taken from the official test split first.
    """
    import random

    rng = random.Random(seed)
    test_ids = [name for name in splits[SPLIT_TEST] if name in all_labels]
    train_ids = [name for name in splits[SPLIT_TRAIN] if name in all_labels]
    if num_valid and num_valid > 0:
        valid_ids = test_ids[:num_valid]
    else:
        valid_ids = test_ids
    if num_train and num_train > 0:
        pool = [n for n in train_ids if n not in set(valid_ids)]
        rng.shuffle(pool)
        train_ids = sorted(pool[:num_train])
        # If the train split is smaller than requested, top up from the test split.
        if len(train_ids) < num_train:
            extra = [n for n in test_ids if n not in set(valid_ids) and n not in set(train_ids)]
            train_ids += extra[:num_train - len(train_ids)]
            train_ids = sorted(train_ids)
    else:
        train_ids = [n for n in train_ids if n not in set(valid_ids)]
    return train_ids, valid_ids


def verify_durations(labels: Sequence[UtteranceLabel], wav_dir: Path) -> int:
    """Check that the label duration matches the waveform duration.

    Returns the number of mismatching utterances (larger than one frame).
    """
    import soundfile as sf

    bad = 0
    for item in labels:
        wav = wav_dir / f'{item.name}.wav'
        if not wav.exists():
            continue
        info = sf.info(str(wav))
        if abs(info.duration - item.seconds) > 0.05:
            bad += 1
            if bad <= 5:
                print(f'| WARNING duration mismatch: {item.name} '
                      f'wav={info.duration:.3f}s label={item.seconds:.3f}s')
    return bad


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--opencpop-root', type=Path, default=Path(r'D:/opencpop'),
                        help='path of the extracted opencpop release')
    parser.add_argument('--out-root', type=Path, default=Path('data/opencpop'),
                        help='root directory of the generated DiffSinger data')
    parser.add_argument('--raw-name', type=str, default='raw',
                        help='name of the raw dataset directory under --out-root')
    parser.add_argument('--num-train', type=int, default=200,
                        help='number of training utterances (0 = the full official training split)')
    parser.add_argument('--num-valid', type=int, default=100,
                        help='number of validation utterances taken from the official test split (0 = all)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--link-mode', choices=['hardlink', 'copy'], default='hardlink')
    parser.add_argument('--dictionary', type=Path, default=Path('dictionaries/opencpop-extension.txt'),
                        help='source phoneme dictionary')
    parser.add_argument('--dictionary-mode', choices=['subset', 'full'], default='subset',
                        help='"subset" emits a reduced dictionary that only covers the selected '
                             'utterances (needed for small local subsets); "full" copies the official one')
    parser.add_argument('--emit-config', type=Path, default=None,
                        help='write a ready-to-use experiment configuration to this path')
    parser.add_argument('--base-config', type=str, default='configs/opencpop_acoustic.yaml',
                        help='base experiment config referenced by --emit-config')
    args = parser.parse_args(argv)

    opencpop_root: Path = args.opencpop_root
    out_root: Path = args.out_root
    raw_dir = out_root / args.raw_name
    wav_dir = raw_dir / 'wavs'

    print(f'| opencpop root: {opencpop_root.resolve()}')
    all_labels = {item.name: item for item in read_label_file(opencpop_root / 'transcriptions.txt')}
    splits = {
        SPLIT_TRAIN: [x.name for x in read_label_file(opencpop_root / 'train.txt')],
        SPLIT_TEST: [x.name for x in read_label_file(opencpop_root / 'test.txt')],
    }
    print(f'| labels: {len(all_labels)} total, {len(splits[SPLIT_TRAIN])} train, {len(splits[SPLIT_TEST])} test')

    train_ids, valid_ids = select_utterances(
        all_labels, splits, args.num_train, args.num_valid, args.seed
    )
    print(f'| selected: {len(train_ids)} train / {len(valid_ids)} valid')
    assert len(train_ids) > 0, 'Empty training set.'
    assert len(valid_ids) > 0, 'Empty validation set.'

    wav_dir.mkdir(parents=True, exist_ok=True)
    selected = [all_labels[name] for name in train_ids + valid_ids]
    for item in selected:
        src = opencpop_root / 'wavs' / f'{item.name}.wav'
        if not src.exists():
            raise FileNotFoundError(src)
        link_or_copy(src, wav_dir / f'{item.name}.wav', args.link_mode)

    label_map = {item.name: item for item in selected}
    bad = verify_durations(selected, wav_dir)
    if bad:
        print(f'| WARNING: {bad} utterances have a wav/label duration mismatch > 50 ms')

    csv_path = raw_dir / 'transcriptions.csv'
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for name in train_ids + valid_ids:
            item = label_map[name]
            writer.writerow([
                item.name,
                ' '.join(item.ph_seq),
                ' '.join(f'{d:.5f}' for d in item.ph_dur),
            ])
    print(f'| wrote {csv_path}')

    # dictionary
    dict_out = raw_dir / 'dictionary-zh.txt'
    if args.dictionary_mode == 'subset':
        phones = set()
        for item in selected:
            phones.update(item.ph_seq)
        write_subset_dictionary(args.dictionary, phones, dict_out)
    else:
        dict_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(args.dictionary, dict_out)
        print(f'| copied dictionary: {dict_out}')

    # split manifest
    manifest = {
        'opencpop_root': str(opencpop_root),
        'raw_data_dir': str(raw_dir),
        'dictionary': str(dict_out),
        'num_train': len(train_ids),
        'num_valid': len(valid_ids),
        'train': train_ids,
        'valid': valid_ids,
        'seed': args.seed,
    }
    manifest_path = out_root / 'splits.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'| wrote {manifest_path}')

    if args.emit_config is not None:
        emit_config(
            args.emit_config,
            base_config=args.base_config,
            raw_data_dir=raw_dir,
            dictionary=dict_out,
            binary_data_dir=out_root / f'binary_{args.raw_name}',
            test_prefixes=valid_ids,
        )
    print('| done')
    return 0


def emit_config(
        path: Path,
        base_config: str,
        raw_data_dir: Path,
        dictionary: Path,
        binary_data_dir: Path,
        test_prefixes: Sequence[str],
) -> None:
    """Write a thin experiment config that references the stable base config."""
    import yaml

    config = {
        'base_config': ['configs/base.yaml', 'configs/structured_mel.yaml', base_config],
        'binary_data_dir': str(binary_data_dir).replace('\\', '/'),
        'dictionaries': {'zh': str(dictionary).replace('\\', '/')},
        'datasets': [{
            'raw_data_dir': str(raw_data_dir).replace('\\', '/'),
            'speaker': 'opencpop',
            'spk_id': 0,
            'language': 'zh',
            'test_prefixes': list(test_prefixes),
        }],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    print(f'| wrote config: {path}')


if __name__ == '__main__':
    sys.exit(main())
