"""Segment both timepoints with SynthSeg, independently of the threshold pipeline.

Reviewer 3 asked for an independent, published deep-learning ventricle
segmentation. SynthSeg labels the left and right lateral ventricles directly
from anatomy, so it needs no midsagittal plane, no brain mask, no depth mask and
no intensity threshold from this project. Each scan is segmented on its own.

Admission CT is run with SynthSeg's CT intensity setting; follow-up ADC (as
released, registered into admission CT space) is run as a generic MR contrast.
Uses SynthSeg 1.0, the model distributed with the public repository.

Each scan is first cropped to its own head bounding box, found from that scan
alone (CT: the largest connected region above -300 HU; ADC: its nonzero
support), with a 10 mm margin. Cropping removes only air and the scanner table.
Non-finite voxels (NaN outside the field of view of registered ADC maps) are
set to 0, the background value SynthSeg expects.
It is needed because SynthSeg holds a float64 posterior for every label over
the whole 1 mm field of view, which on these 240 x 279 mm scans exceeds the
memory of a 16 GB machine. The crop keeps each image's own affine, so outputs
stay in scanner space.

This script only stages inputs and invokes SynthSeg once per modality, so the
network is loaded twice rather than once per scan. Volumes are read from the
CSV SynthSeg writes.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

MARGIN_MM = 10.0
CT_HEAD_HU = -300.0


def head_box(data: np.ndarray, is_ct: bool, spacing: np.ndarray) -> tuple[slice, ...]:
    """Bounding box of the head in this image alone, widened by MARGIN_MM."""
    if is_ct:
        labels, count = ndimage.label(data > CT_HEAD_HU)
        if count == 0:
            raise ValueError("no tissue above the CT head threshold")
        sizes = ndimage.sum_labels(np.ones_like(labels), labels, index=np.arange(1, count + 1))
        mask = labels == (int(np.argmax(sizes)) + 1)
    else:
        mask = data > 0
    if not mask.any():
        raise ValueError("empty head mask")
    margin = np.ceil(MARGIN_MM / spacing).astype(int)
    box = []
    for axis, extent in enumerate(mask.shape):
        hits = np.flatnonzero(mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis)))
        box.append(slice(max(0, hits[0] - margin[axis]), min(extent, hits[-1] + 1 + margin[axis])))
    return tuple(box)


def write_cropped(source: Path, target: Path, is_ct: bool) -> None:
    image = nib.load(source)
    data = np.asarray(image.dataobj, dtype=np.float32)
    spacing = np.asarray(image.header.get_zooms()[:3], dtype=float)
    cropped = image.slicer[head_box(data, is_ct, spacing)]
    values = np.asarray(cropped.dataobj, dtype=np.float32)
    # Registered ADC maps carry NaN outside the source field of view; a single
    # NaN propagates through SynthSeg's resampling and empties the whole output.
    clean = np.where(np.isfinite(values), values, np.float32(0.0))
    header = cropped.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(clean, cropped.affine, header), target)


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
        for target, source in sources.items():
            if not source.is_file():
                raise SystemExit(f"missing {source}")
            if not target.exists():
                write_cropped(source, target, is_ct=target.parent == ct_dir)
    return ct_dir, adc_dir


def run(synthseg: Path, python: Path, images: Path, out: Path, ct: bool, threads: int, crop: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    command = [
        str(python), str(synthseg / "scripts" / "commands" / "SynthSeg_predict.py"),
        "--i", str(images), "--o", str(out / "seg"), "--vol", str(out / "volumes.csv"),
        "--v1", "--threads", str(threads), "--crop", str(crop),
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
    parser.add_argument("--crop", type=int, default=160,
                        help="SynthSeg patch size; 160 is the crop its training scripts use, and keeps memory in 16 GB")
    parser.add_argument("--only", choices=("ct", "adc"))
    args = parser.parse_args()

    subjects = [s.strip() for s in args.subjects.read_text().splitlines() if s.strip()]
    ct_dir, adc_dir = stage(args.root, subjects, args.work)
    if args.only in (None, "ct"):
        run(args.synthseg, args.python, ct_dir, args.work / "out" / "ct", ct=True, threads=args.threads, crop=args.crop)
    if args.only in (None, "adc"):
        run(args.synthseg, args.python, adc_dir, args.work / "out" / "adc", ct=False, threads=args.threads, crop=args.crop)


if __name__ == "__main__":
    main()
