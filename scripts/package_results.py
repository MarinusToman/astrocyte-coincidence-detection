#!/usr/bin/env python3
"""Package results folders as zip archives for deposit, with SHA-256 checksums.

One archive per results set. The two ensembles are split into one archive
per frequency and spacing family so that every archive stays well below
2 GB. Only .npz, .manifest.json and .branch_traces.csv files are included.
SHA256SUMS.txt lists a checksum for every archive.

Usage:
    python scripts/package_results.py [--data-root .] [--out archive]

To check the archives later (from the archive folder):
    python ../scripts/package_results.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from astrosim.conditions import CONDITION_SETS  # noqa: E402

SUFFIXES = (".npz", ".manifest.json", ".branch_traces.csv")
SPLIT_SETS = {"seed_ensemble", "boundary_ensemble"}
CHECKSUM_FILE = "SHA256SUMS.txt"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def result_files(folder: Path):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.name.endswith(SUFFIXES))


def group(set_name: str, files):
    if set_name not in SPLIT_SETS:
        return {"": files}
    groups = defaultdict(list)
    for f in files:
        m = re.match(r"(.+)_seed\d+\.", f.name)
        groups["-" + (m.group(1) if m else "other")].append(f)
    return dict(groups)


def write_zip(path: Path, folder_name: str, files):
    with zipfile.ZipFile(path, "w") as zf:
        for f in files:
            method = zipfile.ZIP_STORED if f.suffix == ".npz" else zipfile.ZIP_DEFLATED
            zf.write(f, f"{folder_name}/{f.name}", compress_type=method)


def package(data_root: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    sums = []
    for set_name, (_, folder_name) in CONDITION_SETS.items():
        folder = data_root / folder_name
        if not folder.is_dir():
            print(f"Skipping {set_name}: {folder} not found")
            continue
        files = result_files(folder)
        for suffix, members in group(set_name, files).items():
            archive = out / f"{folder_name}{suffix}.zip"
            write_zip(archive, folder_name, members)
            digest = sha256(archive)
            sums.append(f"{digest}  {archive.name}")
            print(f"{archive.name}: {len(members)} files, {archive.stat().st_size / 1e6:.0f} MB")
    (out / CHECKSUM_FILE).write_text("\n".join(sums) + "\n")
    print(f"Wrote {out / CHECKSUM_FILE}")


def check(folder: Path):
    lines = (folder / CHECKSUM_FILE).read_text().split("\n")
    bad = 0
    for line in filter(None, lines):
        digest, name = line.split(maxsplit=1)
        ok = sha256(folder / name) == digest
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name}")
    sys.exit(1 if bad else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=".")
    ap.add_argument("--out", default="archive")
    ap.add_argument("--check", action="store_true", help="verify archives in the current folder")
    args = ap.parse_args()
    if args.check:
        check(Path("."))
    else:
        package(Path(args.data_root), Path(args.out))


if __name__ == "__main__":
    main()
