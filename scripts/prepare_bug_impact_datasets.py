#!/usr/bin/env python3
"""
Prepare controlled LIGO datasets for assessing bug-induced tuple attrition.

This creates pretraining train/val datasets:

P1 fixed-full:
  symlinks or copies to the existing fixed train/val split.

P2 fixed-size-control:
  fixed random subsets of P1 with the same train/val counts as P3.

P3 fixed-survivor-matched:
  fixed samples whose parameter tuples survived buggy generation.

The buggy file is used only to identify survivor membership. A retained-buggy
condition is not created because LIGO tuples that trigger the bug are absent
from that file and therefore have no buggy waveform to compare.

The fixed test split is used only for auditing/exclusion and is not copied into
any pretraining dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import h5py


TupleKey = Tuple[float, float, float, float]


@dataclass(frozen=True)
class GroupRef:
    source_path: Path
    group_name: str
    key: TupleKey
    attrs: Dict[str, float]


def tuple_key_from_attrs(attrs) -> TupleKey:
    return (
        round(float(attrs["mass1"]), 12),
        round(float(attrs["mass2"]), 12),
        round(float(attrs["spin1z"]), 12),
        round(float(attrs["spin2z"]), 12),
    )


def attrs_to_metadata(attrs) -> Dict[str, float]:
    names = [
        "mass1",
        "mass2",
        "mtotal",
        "q",
        "spin1z",
        "spin2z",
        "chi_eff",
        "final_distance_for_snr",
        "target_snr",
    ]
    return {name: float(attrs[name]) for name in names}


def count_h5_groups(path: Path) -> int:
    with h5py.File(path, "r") as h5:
        return len(h5.keys())


def build_index(paths: Sequence[Path], label: str) -> Dict[TupleKey, GroupRef]:
    index: Dict[TupleKey, GroupRef] = {}
    duplicates: List[TupleKey] = []

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"{label} source not found: {path}")
        with h5py.File(path, "r") as h5:
            for group_name in sorted(h5.keys()):
                group = h5[group_name]
                key = tuple_key_from_attrs(group.attrs)
                if key in index:
                    duplicates.append(key)
                    continue
                index[key] = GroupRef(
                    source_path=path,
                    group_name=group_name,
                    key=key,
                    attrs=attrs_to_metadata(group.attrs),
                )

    if duplicates:
        examples = duplicates[:5]
        raise RuntimeError(
            f"{label} index has duplicate parameter tuples. "
            f"Found {len(duplicates)} duplicates; examples={examples}"
        )

    return index


def reset_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output path exists; use --overwrite: {path}")
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=False)


def link_or_copy_file(source: Path, dest: Path, copy: bool) -> None:
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if copy:
        shutil.copy2(source, dest)
    else:
        os.symlink(source, dest)


def write_h5_subset(refs: Sequence[GroupRef], output_h5: Path, output_csv: Path) -> None:
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    metadata_fields = [
        "waveform_id",
        "source_file",
        "source_group",
        "mass1",
        "mass2",
        "mtotal",
        "q",
        "spin1z",
        "spin2z",
        "chi_eff",
        "final_distance_for_snr",
        "target_snr",
    ]

    with h5py.File(output_h5, "w") as out_h5, output_csv.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=metadata_fields)
        writer.writeheader()

        open_sources: Dict[Path, h5py.File] = {}
        try:
            for idx, ref in enumerate(refs):
                source = open_sources.get(ref.source_path)
                if source is None:
                    source = h5py.File(ref.source_path, "r")
                    open_sources[ref.source_path] = source

                target_name = f"waveform_{idx:06d}"
                source.copy(source[ref.group_name], out_h5, name=target_name)

                row = {
                    "waveform_id": idx,
                    "source_file": str(ref.source_path),
                    "source_group": ref.group_name,
                }
                row.update(ref.attrs)
                writer.writerow(row)
        finally:
            for source in open_sources.values():
                source.close()


def write_metadata_csv(refs: Sequence[GroupRef], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    metadata_fields = [
        "waveform_id",
        "source_file",
        "source_group",
        "mass1",
        "mass2",
        "mtotal",
        "q",
        "spin1z",
        "spin2z",
        "chi_eff",
        "final_distance_for_snr",
        "target_snr",
    ]

    with output_csv.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=metadata_fields)
        writer.writeheader()
        for idx, ref in enumerate(refs):
            row = {
                "waveform_id": idx,
                "source_file": str(ref.source_path),
                "source_group": ref.group_name,
            }
            row.update(ref.attrs)
            writer.writerow(row)


def sample_refs(refs: Sequence[GroupRef], count: int, seed: int) -> List[GroupRef]:
    if count > len(refs):
        raise ValueError(f"Cannot sample {count} refs from only {len(refs)} available")
    rng = random.Random(seed)
    sampled = rng.sample(list(refs), count)
    return sorted(sampled, key=lambda ref: ref.key)


def summarize_by_m1(refs: Iterable[GroupRef]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for ref in refs:
        m1 = f"{ref.key[0]:.12g}"
        summary[m1] = summary.get(m1, 0) + 1
    return dict(sorted(summary.items(), key=lambda item: float(item[0])))


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare P1-P3 LIGO attrition datasets")
    parser.add_argument("--fixed-train-h5", required=True, type=Path)
    parser.add_argument("--fixed-val-h5", required=True, type=Path)
    parser.add_argument("--fixed-test-h5", required=True, type=Path)
    parser.add_argument(
        "--buggy-h5",
        required=True,
        type=Path,
        nargs="+",
        help="One or more HDF5 files containing all buggy samples. Can pass full waveforms.h5 or train/val split files.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--copy-p1", action="store_true", help="Copy P1 train/val instead of symlinking")
    args = parser.parse_args()

    output_dir = args.output_dir
    reset_output_dir(output_dir, args.overwrite)

    print("Building fixed train index...")
    fixed_train = build_index([args.fixed_train_h5], "fixed train")
    print("Building fixed val index...")
    fixed_val = build_index([args.fixed_val_h5], "fixed val")
    print("Building fixed test index...")
    fixed_test = build_index([args.fixed_test_h5], "fixed test")
    print("Building buggy index...")
    buggy = build_index(args.buggy_h5, "buggy")

    fixed_train_keys = set(fixed_train)
    fixed_val_keys = set(fixed_val)
    fixed_test_keys = set(fixed_test)
    buggy_keys = set(buggy)

    overlap_train = sorted(buggy_keys & fixed_train_keys)
    overlap_val = sorted(buggy_keys & fixed_val_keys)
    overlap_test = sorted(buggy_keys & fixed_test_keys)
    unknown_buggy = sorted(buggy_keys - fixed_train_keys - fixed_val_keys - fixed_test_keys)

    print(f"fixed_train={len(fixed_train)} fixed_val={len(fixed_val)} fixed_test={len(fixed_test)}")
    print(f"buggy_total={len(buggy)}")
    print(
        "buggy membership against fixed split: "
        f"train={len(overlap_train)} val={len(overlap_val)} "
        f"test_excluded={len(overlap_test)} unknown={len(unknown_buggy)}"
    )

    if unknown_buggy:
        raise RuntimeError(
            "Some buggy tuples were not found in the fixed train/val/test split. "
            f"unknown_count={len(unknown_buggy)}, examples={unknown_buggy[:5]}"
        )

    # P1: full fixed train/val for pretraining; fixed test remains held out.
    p1_dir = output_dir / "P1_fixed_full"
    p1_dir.mkdir()
    link_or_copy_file(args.fixed_train_h5, p1_dir / "train.h5", args.copy_p1)
    link_or_copy_file(args.fixed_val_h5, p1_dir / "val.h5", args.copy_p1)
    write_metadata_csv(
        sorted(fixed_train.values(), key=lambda ref: ref.key),
        p1_dir / "train_metadata.csv",
    )
    write_metadata_csv(
        sorted(fixed_val.values(), key=lambda ref: ref.key),
        p1_dir / "val_metadata.csv",
    )

    p3_train_refs = [fixed_train[key] for key in overlap_train]
    p3_val_refs = [fixed_val[key] for key in overlap_val]

    # P2: same train/val counts as P3, sampled from fixed P1 train/val.
    p2_train_refs = sample_refs(list(fixed_train.values()), len(p3_train_refs), args.seed)
    p2_val_refs = sample_refs(list(fixed_val.values()), len(p3_val_refs), args.seed + 1)

    jobs = [
        ("P2_fixed_size_control", p2_train_refs, p2_val_refs),
        ("P3_fixed_matched_to_buggy", p3_train_refs, p3_val_refs),
    ]

    for name, train_refs, val_refs in jobs:
        dataset_dir = output_dir / name
        dataset_dir.mkdir()
        print(f"Writing {name}: train={len(train_refs)} val={len(val_refs)}")
        write_h5_subset(train_refs, dataset_dir / "train.h5", dataset_dir / "train_metadata.csv")
        write_h5_subset(val_refs, dataset_dir / "val.h5", dataset_dir / "val_metadata.csv")

    manifest = {
        "seed": args.seed,
        "fixed_train_h5": str(args.fixed_train_h5),
        "fixed_val_h5": str(args.fixed_val_h5),
        "fixed_test_h5": str(args.fixed_test_h5),
        "buggy_h5": [str(path) for path in args.buggy_h5],
        "output_dir": str(output_dir),
        "policy": {
            "final_fixed_test_excluded_from_pretraining": True,
            "p1_uses_fixed_train_and_fixed_val_only": True,
            "p2_random_fixed_subset_same_counts_as_p3": True,
            "p3_fixed_tuples_surviving_buggy_generation": True,
            "buggy_data_used_only_for_survivor_membership": True,
            "no_retained_buggy_condition": True,
        },
        "counts": {
            "P1_fixed_full": {
                "train": count_h5_groups(output_dir / "P1_fixed_full" / "train.h5"),
                "val": count_h5_groups(output_dir / "P1_fixed_full" / "val.h5"),
            },
            "P2_fixed_size_control": {
                "train": len(p2_train_refs),
                "val": len(p2_val_refs),
            },
            "P3_fixed_matched_to_buggy": {
                "train": len(p3_train_refs),
                "val": len(p3_val_refs),
            },
            "buggy_excluded_because_in_fixed_test": len(overlap_test),
            "buggy_unknown": len(unknown_buggy),
        },
        "by_m1": {
            "P2_train": summarize_by_m1(p2_train_refs),
            "P3_train": summarize_by_m1(p3_train_refs),
        },
    }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote manifest: {manifest_path}")
    print(json.dumps(manifest["counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
