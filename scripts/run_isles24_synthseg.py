"""Segment both timepoints with SynthSeg, independently of the threshold pipeline.

Reviewer 3 asked for an independent, published deep-learning ventricle
segmentation. SynthSeg labels the left and right lateral ventricles directly
from anatomy, so it needs no midsagittal plane, no brain mask, no depth mask and
no intensity threshold from this project. Each scan is segmented on its own.

Admission CT is run with SynthSeg's CT intensity setting; follow-up ADC (as
released, registered into admission CT space) is run as a generic MR contrast.
Uses SynthSeg 1.0, the model distributed with the public repository.

This script only stages inputs and invokes SynthSeg once per modality, so the
network is loaded twice rather than once per scan. Volumes are read from the
CSV SynthSeg writes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path


def stage(root: Path, subjects: list[str], work: Path) -> tuple[Path, Path]:
    ct_dir, adc_dir = work / "in" / "ct", work / "in" / "adc"
    for folder in (ct_dir, adc_dir):
        folder.mkdir(parents=True, exist_ok=True)
    for subject in subjects:
        sources = {
            ct_dir / f"{subject}.nii.gz": root / "raw_data" / subject / "ses-01" / f"{subject}_ses-01_ncct.nii.gz",
            adc_dir / f"{subject}.nii.gz": root / "derivatives" / subject / "ses-02"
            / f"{subject}_ses-02_space-ncct_adc.nii.gz",
        }
        for link, source in sources.items():
            if not source.is_file():
                raise SystemExit(f"missing {source}")
            if not link.exists():
                os.symlink(source, link)
    return ct_dir, adc_dir


def run(synthseg: Path, python: Path, images: Path, out: Path, ct: bool, threads: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    command = [
        str(python), str(synthseg / "scripts" / "commands" / "SynthSeg_predict.py"),
        "--i", str(images), "--o", str(out / "seg"), "--vol", str(out / "volumes.csv"),
        "--v1", "--threads", str(threads),
    ]
    if ct:
        command.append("--ct")
    subprocess.run(command, check=True, cwd=synthseg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--synthseg", type=Path, required=True, help="SynthSeg repository checkout")
    parser.add_argument("--python", type=Path, required=True, help="interpreter with TensorFlow")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only", choices=("ct", "adc"))
    args = parser.parse_args()

    subjects = [s.strip() for s in args.subjects.read_text().splitlines() if s.strip()]
    ct_dir, adc_dir = stage(args.root, subjects, args.work)
    if args.only in (None, "ct"):
        run(args.synthseg, args.python, ct_dir, args.work / "out" / "ct", ct=True, threads=args.threads)
    if args.only in (None, "adc"):
        run(args.synthseg, args.python, adc_dir, args.work / "out" / "adc", ct=False, threads=args.threads)


if __name__ == "__main__":
    main()
