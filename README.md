# Ventricular asymmetry after ischemic stroke (ISLES 2024)

Analysis code for:

> A. Rustagi and Swetha M. P., "Persistent Pre-Existing Ventricular Asymmetry
> After Ischemic Stroke: A Per-Subject Baseline for Single-Scan and Learned
> Mass-Effect Measurement."

The code measures left–right lateral-ventricle fluid asymmetry on admission
non-contrast CT and on follow-up ADC, both as released by ISLES 2024 in
admission-CT space. It then tests how much of the follow-up asymmetry was
already present at admission.

No imaging, masks or per-subject measurements are included. Everything here
regenerates from the public data.

## Data

ISLES 2024 training release: E. de la Rosa et al., *Ischemic Stroke Lesion
Segmentation Challenge 2024*, Zenodo, 2024,
[doi:10.5281/zenodo.10991145](https://doi.org/10.5281/zenodo.10991145) (CC BY).
Extract it so that one directory holds `raw_data/` and `derivatives/`. Below,
that directory is `$ROOT`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Run the scripts from the repository root, as modules (`python -m scripts.…`).
Outputs go to `outputs/`, which git ignores.

## Endpoint and sign convention

Asymmetry is A = 100 · (V_L − V_R) / (V_L + V_R). V_L and V_R are the
patient's left and right fluid volumes in a ±45 mm band around the
midsagittal plane.

`poroedema.mass_effect` names its two sides `left_ml` and `right_ml` after the
low-index and high-index halves of the first array axis. They are not named
after anatomy. It computes 100 · (high − low) / total. Every ISLES 2024
admission CT has its first axis running toward the patient's left (LPS or LAS).
So `right_ml` is the patient's left, and the code's number equals A above.
Check the orientation before you run this on another dataset.

## Reproducing the paper

```bash
# Eligibility and exclusions
python -m scripts.screen_isles24_cohort --root $ROOT
python -m scripts.screen_isles24_adc_contrast --root $ROOT
python -m scripts.extract_isles24_outcomes --root $ROOT

# Paired measurement: protocol v1 (no depth mask) and v2 (12 mm depth mask)
python -m scripts.measure_isles24_paired_mass_effect --root $ROOT --ventricular-depth-mm 0
python -m scripts.measure_isles24_paired_mass_effect --root $ROOT --out outputs/isles24-paired-v2

# Persistence, noise reduction from pairing, mask comparison, figure
python -m scripts.analyse_isles24_asymmetry_persistence
python -m scripts.bootstrap_isles24_noise_reduction
python -m scripts.compare_isles24_mask_noise
python -m scripts.plot_isles24_asymmetry_persistence
```

The revision analyses use the subjects that are usable under both protocols:

```bash
python - <<'PY'
import csv
usable = lambda p: {r["subject"] for r in csv.DictReader(open(p)) if r["usable"] == "True"}
shared = usable("outputs/isles24-paired-mass-effect/paired_mass_effect.csv") & usable("outputs/isles24-paired-v2/paired_mass_effect.csv")
open("outputs/shared_subjects.txt", "w").write("\n".join(sorted(shared)) + "\n")
PY

# Threshold sweep, variance decomposition by infarct size, variance algebra,
# sample size, included-vs-excluded comparison, comparison with single-scan
# readouts, and learned prediction with and without the admission baseline
python -m scripts.analyse_isles24_revision_stats --subjects outputs/shared_subjects.txt --out outputs/revision-stats

# Independent midsagittal plane and brain mask at each timepoint, plus a
# plane-perturbation grid (slow: about 10 min per subject)
python -m scripts.measure_isles24_asymmetry_robustness --root $ROOT --subjects outputs/shared_subjects.txt
python -m scripts.analyse_isles24_asymmetry_robustness \
    --table outputs/isles24-asymmetry-robustness/robustness_long.csv --out outputs/robustness
```

### SynthSeg

This is an independent ventricle segmentation. It uses no plane, mask or
threshold from this pipeline. It needs a checkout of
[SynthSeg](https://github.com/BBillot/SynthSeg) with its model files, plus a
Python environment with TensorFlow. Recent NumPy releases removed `np.int`. If
SynthSeg's `ext/lab2im/utils.py` still uses it, change it to `int`.

```bash
python -m scripts.run_isles24_synthseg --root $ROOT --subjects outputs/shared_subjects.txt \
    --work work/synthseg --synthseg /path/to/SynthSeg --python /path/to/tf-env/bin/python --threads 4
python -m scripts.analyse_isles24_synthseg --subjects outputs/shared_subjects.txt \
    --ct-volumes work/synthseg/out/ct/volumes.csv --adc-volumes work/synthseg/out/adc/volumes.csv \
    --v1 outputs/isles24-paired-mass-effect/paired_mass_effect.csv \
    --v2 outputs/isles24-paired-v2/paired_mass_effect.csv --out outputs/synthseg
```

### Manual reference

`export_isles24_manual_delineation` builds a packet of scans with coded names
for blinded tracing (label 1 = left lateral ventricle, 2 = right). The key
that maps codes back to subjects goes in a separate folder that the rater does
not open. After tracing, `analyse_isles24_manual_agreement` unblinds the scans
and reports Dice, ICC(2,1) and Bland–Altman agreement against the pipeline and
SynthSeg.

## License

MIT. See `LICENSE`.
