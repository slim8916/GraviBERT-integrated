#!/usr/bin/env python3
"""
Split a fixed GraviBERT test HDF5 into two subsets:

T_ok:
  fixed-test parameter tuples that are present in a buggy-generation HDF5.

T_fail:
  fixed-test parameter tuples that are absent from a buggy-generation HDF5.

This is useful for isolating whether a buggy-pretrained model is worse
specifically on parameter regions that the buggy generator dropped.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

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


def attrs_to_metadata(attrs) -> Dict[str, float | str]:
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
    row: Dict[str, float | str] = {}
    for name in names:
        row[name] = float(attrs[name]) if name in attrs else ""
    return row


def reset_output_dir(path: Path, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise FileExistsError(f"Output path exists; use --overwrite: {path}")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=False)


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
        raise RuntimeError(
            f"{label} index has duplicate parameter tuples: "
            f"{len(duplicates)} duplicates, examples={duplicates[:5]}"
        )
    return index


def write_h5_subset(refs: Sequence[GroupRef], output_h5: Path, output_csv: Path) -> None:
    output_h5.parent.mkdir(parents=True, exist_ok=True)

    fields = [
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
        writer = csv.DictWriter(csv_file, fieldnames=fields)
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


def summarize_mass_grid(refs: Sequence[GroupRef]) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for ref in refs:
        m1 = f"{ref.key[0]:.12g}"
        summary[m1] = summary.get(m1, 0) + 1
    return dict(sorted(summary.items(), key=lambda item: float(item[0])))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-test-h5", required=True, type=Path)
    parser.add_argument(
        "--buggy-h5",
        required=True,
        type=Path,
        nargs="+",
        help="One or more buggy-generation HDF5 files, usually buggy_raw/waveforms.h5.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reset_output_dir(args.output_dir, args.overwrite)

    print("Building fixed test index...")
    fixed_test = build_index([args.fixed_test_h5], "fixed test")
    print("Building buggy index...")
    buggy = build_index(args.buggy_h5, "buggy")

    fixed_keys = set(fixed_test)
    buggy_keys = set(buggy)

    survived_keys = sorted(fixed_keys & buggy_keys)
    failed_keys = sorted(fixed_keys - buggy_keys)

    survived_refs = [fixed_test[key] for key in survived_keys]
    failed_refs = [fixed_test[key] for key in failed_keys]

    survived_dir = args.output_dir / "T_ok_fixed_test_buggy_survived"
    failed_dir = args.output_dir / "T_fail_fixed_test_buggy_failed"

    write_h5_subset(
        survived_refs,
        survived_dir / "test.h5",
        survived_dir / "metadata.csv",
    )
    write_h5_subset(
        failed_refs,
        failed_dir / "test.h5",
        failed_dir / "metadata.csv",
    )

    manifest = {
        "definition": {
            "T_ok_fixed_test_buggy_survived": (
                "Fixed test parameter tuples present in the buggy-generation HDF5."
            ),
            "T_fail_fixed_test_buggy_failed": (
                "Fixed test parameter tuples absent from the buggy-generation HDF5."
            ),
            "tuple_key": ["mass1", "mass2", "spin1z", "spin2z"],
            "tuple_rounding_decimals": 12,
        },
        "inputs": {
            "fixed_test_h5": str(args.fixed_test_h5),
            "buggy_h5": [str(path) for path in args.buggy_h5],
        },
        "counts": {
            "fixed_test_total": len(fixed_test),
            "buggy_total": len(buggy),
            "T_ok_fixed_test_buggy_survived": len(survived_refs),
            "T_fail_fixed_test_buggy_failed": len(failed_refs),
        },
        "outputs": {
            "T_ok_fixed_test_buggy_survived": {
                "test_h5": str(survived_dir / "test.h5"),
                "metadata_csv": str(survived_dir / "metadata.csv"),
            },
            "T_fail_fixed_test_buggy_failed": {
                "test_h5": str(failed_dir / "test.h5"),
                "metadata_csv": str(failed_dir / "metadata.csv"),
            },
        },
        "mass1_counts": {
            "T_ok_fixed_test_buggy_survived": summarize_mass_grid(survived_refs),
            "T_fail_fixed_test_buggy_failed": summarize_mass_grid(failed_refs),
        },
    }

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(json.dumps(manifest["counts"], indent=2))
    print(f"Wrote manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
