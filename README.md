# Dual-model concordance QA for vestibular schwannoma auto-contouring

Code for the study *"Dual-model concordance as a training-free safety check for automated vestibular schwannoma
contouring in Gamma Knife radiosurgery: robustness to sequence shift and dosimetric consequences"* (citation to be
added on publication).

## What this project does

Deep-learning models can contour vestibular schwannoma on MRI, but before a contour is used for Gamma Knife planning a
clinic needs to know which individual contours may be wrong, without a ground truth to compare against.

This code runs two independently trained nnU-Net models on each scan, keeps one tumour component per model, and
measures how well the two contours agree (Dice similarity coefficient and 95th-percentile Hausdorff distance). The
agreement assigns each scan to a review tier:

| Tier | Rule (agreement between the two models) | Suggested review |
|---|---|---|
| Green | DSC ≥ 0.90 and HD95 ≤ 1.5 mm | quick review |
| Yellow | all others | full review |
| Red | DSC < 0.70 or HD95 > 3.5 mm | re-contour |

The check needs no labels and no training on new data, only a second, independently trained model. No tier is meant
to allow planning on an unedited contour.

The repository also contains the evaluation used in the study: geometric accuracy against the clinical contour,
comparison with single-model confidence and a supervised meta-learner, analysis of expert grades, dosimetry on the
clinical Gamma Knife dose distribution, a surrogate re-planning model, and a site threshold recalibration.
Results are reported in the paper only.

## Names used in the code

The code keeps the internal names used during the analysis.

| Code | Paper |
|---|---|
| `Arm A`, `ArmA_ceT1`, dataset 301 | ceT1 (contrast-enhanced T1-weighted MRI) |
| `Arm B`, `ArmB_hrT2` / `ArmB_T2`, dataset 302 | hrT2 (T2-weighted MRI) |
| `Our_Model`, "our model" | Model A (nnU-Net trained in this study) |
| `Kujawa` | Model B (public nnU-Net of Kujawa et al., 2024) |
| `Ensemble_Max` | Ensemble Max (voxel-wise maximum of both probability maps; hrT2 only) |
| blob gate, `AnatomicalBlobGate`, Top-1 | component selection (top-ranked connected component) |
| `*_Final` masks | final contour used for every reported result |
| dual-model gate, Green / Yellow / Red | concordance gate and tiers |
| boundary recovery, `*_FinalRec` masks | an optional smoothing step that is not used in any reported result |

## Layout

```
config/paths.example.yaml    copy to config/paths.yaml and set your paths (paths.yaml is git-ignored)
vsseg/                       library shared by all scripts
  metrics.py                 DSC, HD95, ASSD, NSD@1mm, RVE, recall, precision (exact surface distances)
  postprocess.py             thresholding, connected components, component selection
  blob_gate.py               3D CNN + position/volume features that score candidate components
  features.py                24 uncertainty / shape / intensity / position features (meta-learner)
  triage.py                  concordance gate, meta-learner tiers
  registration.py            rigid hrT2 -> ceT1 registration
  dosimetry.py               mask -> RTDOSE grid; coverage, selectivity, PCI, GI, DVH metrics
  stats.py                   Wilcoxon, Holm, bootstrap and Wilson CIs, two one-sided tests
  labels.py                  display labels (Model A / Model B) for figures
scripts/
  01_data_prep/              DICOM / RTSTRUCT -> NIfTI, N4, registration, nnU-Net dataset assembly, cohort tables
  02_nnunet/                 fold split, training commands, out-of-fold inference (see README there)
  03_baselines/              Model B inference and the zero-shot comparison models (see README there)
  04_gt_calibration/         partial-volume-corrected rasterisation of the reference contour
  05_blob_gate/              component-selection network: candidate extraction and training
  06_internal_cv/            out-of-fold evaluation and the meta-learner training table
  07_external_eval/          external pipeline (component selection, geometry, QA features)
  08_triage/                 concordance tiers, meta-learner
  09_dosimetry/              fixed-plan dosimetry, plan inclusion, surrogate re-planning
  10_expert_review/          expert-grading analysis
  11_tables_figures/         summary tables and figures
  12_extra_analyses/         morphometry, triage accuracy, workload-risk curves, failure modes, margins
  13_site_calibration/       site threshold recalibration and its figure
  check_regression.py        checks that this code reproduces the original analysis outputs
docs/
  PRESPECIFICATION_site_calibration.md   protocol of the site recalibration, written before any result
weights/README.md            trained weights (not stored here)
```

## Installation

Python 3.12. CPU is enough for every stage except nnU-Net training and inference (stages 02 and 03).

```bash
pip install -r requirements.txt
cp config/paths.example.yaml config/paths.yaml        # then edit the paths
```

nnU-Net v2 is needed only for stages 02 and 03 (`pip install nnunetv2`).

## Data

The development data are public:
[TCIA Vestibular-Schwannoma-SEG](https://www.cancerimagingarchive.net/collection/vestibular-schwannoma-seg/) and
[UCSD-VS-Longitudinal](https://www.cancerimagingarchive.net/collection/ucsd-vs-longitudinal/).
The institutional test cohort cannot be shared because of patient privacy. No patient data are stored in this
repository.

## Run order

`<work>` is `outputs.work_dir` and `<res>` is `outputs.results_dir` in `config/paths.yaml`. Every script describes
its inputs and outputs at the top (`python <script> -h`).

```bash
python scripts/06_internal_cv/run_internal_cv.py --out-dir <work>/internal_cv
python scripts/07_external_eval/run_external_pipeline.py --mode final --arms A B --run final --compare-gate-norm
python scripts/08_triage/dual_gate_tiers.py --qa-csv <work>/final/Master_Full_Geometric_QA_Report.csv --out-dir <res>/triage
python scripts/08_triage/meta_learner.py --train-csv <work>/internal_cv/<training table> \
       --qa-csv <work>/final/Master_Full_Geometric_QA_Report.csv --out-dir <res>/triage/metalearner
python scripts/09_dosimetry/run_dosimetry.py --cases-dir <work>/final/cases --masks Final \
       --out <res>/dosimetry/Dosimetry_PerCase.csv --dose-frame T1Gd_identity --rx-source rtplan \
       --exclusions dosimetry_exclusions.csv
python scripts/09_dosimetry/tier_dosimetry_stats.py ...
python scripts/10_expert_review/analyze_expert_grading.py ... [--grade-override <case:column:grade:reason>]

# surrogate re-planning (patient-specific dose-falloff model; organs at risk from RTSTRUCT; margins on the AI contour)
python scripts/09_dosimetry/surrogate_replan.py --cases-dir <work>/final/cases \
       --included <res>/dosimetry/Dosimetry_PerCase_Included.csv \
       --out <work>/Surrogate_Replan_PerCase.csv --cache-dir <work>/surrogate_cache
python scripts/09_dosimetry/surrogate_replan.py --summarise <per-case csv> \
       --tiers <res>/triage/Dual_Model_Gate_Tiers_PerCase.csv --out-dir <res>/dosimetry

# further analyses
python scripts/12_extra_analyses/case_morphometry.py --run-dir <work>/final --out <res>/extra/Case_Morphometry.csv
python scripts/12_extra_analyses/extra_analyses.py --results <res> --grading-xlsx <private grading workbook>
python scripts/12_extra_analyses/qa_risk_coverage.py --results <res> --fig-dir <figures>
python scripts/12_extra_analyses/failure_modes.py --results <res>
python scripts/12_extra_analyses/margin_calibration.py --run-dir <work>/final --results <res>
python scripts/12_extra_analyses/review_response_checks.py --results <res> --rx-csv <private rx table>
python scripts/12_extra_analyses/submission_checks.py --results <res>

# site threshold recalibration (protocol in docs/PRESPECIFICATION_site_calibration.md)
python scripts/13_site_calibration/threshold_calibration.py grid      # then: choose, write, concordance
python scripts/09_dosimetry/surrogate_replan.py --cases-dir <work>/site_calibration/threshold/cases \
       --included <res>/dosimetry/Dosimetry_PerCase_Included.csv \
       --out <res>/site_calibration/threshold_Surrogate_PerCase.csv \
       --cache-dir <work>/site_calibration/surrogate_cache --model-variants DSCopt VolMatch --cases <test IDs>
python scripts/13_site_calibration/threshold_calibration.py summarise
python scripts/13_site_calibration/fig_threshold_calibration.py --results <res> --out-dir <figures>
```

There are no per-case rules. In bilateral patients, the component is selected on the treated side taken from the
clinical record (`--bilateral-rule treated_side`).

## Reproducibility

`scripts/check_regression.py` compares this code (run with `--mode legacy`) with the outputs of the original analysis
notebooks.

## Weights

Not stored in this repository; see `weights/README.md`.

## Citation

To be added on publication.

## Licence

Code: MIT (see `LICENSE`). Third-party models and datasets keep their own licences.
