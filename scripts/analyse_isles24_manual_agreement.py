"""Agreement of the threshold pipeline and SynthSeg with manual delineation.

The rater traced label 1 = patient's left and label 2 = patient's right lateral
ventricle on 20 blinded scans (see export_isles24_manual_delineation). This
unblinds them with the key and compares, per scan:

  * asymmetry from the manual masks against asymmetry from the protocol v1 and
    v2 pipelines and from SynthSeg (Pearson r, ICC(2,1), Bland-Altman);
  * Dice of the manual lateral ventricles against SynthSeg (whole and per side)
    and against the v2 pipeline's central fluid mask.

The pipeline mask is not a lateral-ventricle segmentation: it is all fluid in
the deep central band, including the third ventricle, so its Dice against a
lateral-ventricle trace is bounded below 1 by definition. The endpoint is the
left-right ratio, and agreement on that is the quantity that matters.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from poroedema.agreement import asymmetry_percent, bland_altman, dice, icc_2_1
from poroedema.mass_effect import (
    CENTRAL_HALF_WIDTH_MM,
    VENTRICULAR_DEPTH_MM,
    cerebrospinal_fluid_mask,
    computed_tomography_fluid_mask,
    deep_brain_mask,
    estimate_midsagittal_plane,
)

SYNTHSEG_LEFT = (4, 5)
SYNTHSEG_RIGHT = (43, 44)


def pipeline_masks(root: Path, subject: str, timepoint: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v2 central fluid on each side of the plane, as the measurement pipeline builds it."""
    ct_image = nib.load(root / "raw_data" / subject / "ses-01" / f"{subject}_ses-01_ncct.nii.gz")
    spacing = np.abs(np.diag(ct_image.affine)[:3])
    ct = np.asarray(ct_image.dataobj, dtype=np.float32)
    adc = np.asarray(nib.load(
        root / "derivatives" / subject / "ses-02" / f"{subject}_ses-02_space-ncct_adc.nii.gz"
    ).dataobj, dtype=np.float32)
    midline = estimate_midsagittal_plane(ct[::2, ::2, :]).index * 2
    brain = adc > 0
    brain &= deep_brain_mask(brain, spacing, VENTRICULAR_DEPTH_MM)
    fluid = (computed_tomography_fluid_mask(ct) if timepoint == "admission_ct" else cerebrospinal_fluid_mask(adc)) & brain
    half = int(round(CENTRAL_HALF_WIDTH_MM / spacing[0]))
    index = np.arange(fluid.shape[0])[:, None, None]
    band = np.abs(index - midline) <= half
    high = fluid & band & (index > midline)
    low = fluid & band & (index < midline)
    return fluid & band, high, low


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--synthseg", type=Path, required=True, help="SynthSeg work dir (out/ct/seg, out/adc/seg)")
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with (args.packet / "_key_do_not_open_until_done" / "key.csv").open() as handle:
        key = list(csv.DictReader(handle))
    reference = {}
    for protocol in ("v1", "v2"):
        with getattr(args, protocol).open() as handle:
            reference[protocol] = {r["subject"]: r for r in csv.DictReader(handle) if r.get("usable") == "True"}

    rows = []
    for entry in key:
        mask_path = args.packet / "masks" / f"{entry['code']}_mask.nii.gz"
        if not mask_path.is_file():
            continue
        subject, timepoint = entry["subject"], entry["timepoint"]
        manual_image = nib.load(mask_path)
        manual = np.asarray(manual_image.dataobj).astype(np.int16)
        voxel_ml = float(abs(np.linalg.det(manual_image.affine[:3, :3])) / 1000.0)
        left, right = manual == 1, manual == 2

        modality = "ct" if timepoint == "admission_ct" else "adc"
        seg_image = nib.load(args.synthseg / "out" / modality / "seg" / f"{subject}_synthseg.nii.gz")
        seg = np.asarray(resample_from_to(seg_image, manual_image, order=0).dataobj).astype(np.int16)
        s_left, s_right = np.isin(seg, SYNTHSEG_LEFT), np.isin(seg, SYNTHSEG_RIGHT)

        fluid, p_high, p_low = pipeline_masks(args.root, subject, timepoint)
        column = "baseline_asymmetry_percent" if timepoint == "admission_ct" else "followup_asymmetry_percent"
        rows.append({
            "code": entry["code"], "subject": subject, "timepoint": timepoint,
            "manual_left_ml": float(left.sum()) * voxel_ml, "manual_right_ml": float(right.sum()) * voxel_ml,
            "synthseg_left_ml": float(s_left.sum()) * voxel_ml, "synthseg_right_ml": float(s_right.sum()) * voxel_ml,
            "a_manual": asymmetry_percent(left.sum(), right.sum()),
            "a_synthseg": asymmetry_percent(s_left.sum(), s_right.sum()),
            "a_v2": float(reference["v2"][subject][column]),
            "a_v1": float(reference["v1"][subject][column]),
            "dice_synthseg_lv": dice(left | right, s_left | s_right),
            "dice_synthseg_left": dice(left, s_left),
            "dice_synthseg_right": dice(right, s_right),
            "dice_pipeline_v2_lv": dice(left | right, fluid),
            # Sides agree if the pipeline's high-index side holds the manual left ventricle.
            "pipeline_high_index_is_left": bool((left & p_high).sum() > (left & p_low).sum()),
        })

    summary: dict[str, object] = {"generated_at_utc": datetime.now(UTC).isoformat(), "scans": len(rows)}
    if len(rows) >= 2:
        manual_a = np.asarray([r["a_manual"] for r in rows])
        for method in ("a_synthseg", "a_v2", "a_v1"):
            values = np.asarray([r[method] for r in rows])
            summary[f"{method}_vs_manual"] = {
                "pearson_r": float(np.corrcoef(values, manual_a)[0, 1]),
                "icc_2_1": icc_2_1(np.column_stack([values, manual_a])),
                "bland_altman_method_minus_manual": bland_altman(values, manual_a),
            }
        for side in ("left", "right"):
            m = np.asarray([r[f"manual_{side}_ml"] for r in rows])
            s = np.asarray([r[f"synthseg_{side}_ml"] for r in rows])
            summary[f"synthseg_{side}_volume_vs_manual"] = {
                "icc_2_1": icc_2_1(np.column_stack([s, m])), "bland_altman_ml": bland_altman(s, m),
            }
        for name in ("dice_synthseg_lv", "dice_synthseg_left", "dice_synthseg_right", "dice_pipeline_v2_lv"):
            values = np.asarray([r[name] for r in rows])
            summary[name] = {"median": float(np.nanmedian(values)), "range": [float(np.nanmin(values)),
                                                                             float(np.nanmax(values))]}
        summary["pipeline_side_convention_confirmed"] = f"{sum(r['pipeline_high_index_is_left'] for r in rows)}/{len(rows)}"
        for timepoint in ("admission_ct", "followup_adc"):
            sub = [r for r in rows if r["timepoint"] == timepoint]
            if len(sub) >= 2:
                summary[f"icc_manual_vs_v2_{timepoint}"] = icc_2_1(
                    np.column_stack([[r["a_v2"] for r in sub], [r["a_manual"] for r in sub]])
                )

    args.out.mkdir(parents=True, exist_ok=True)
    if rows:
        with (args.out / "manual_agreement.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
