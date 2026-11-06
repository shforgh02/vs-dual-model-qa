# Pre-specification — site calibration (written 2026-11-05, before any calibration result was computed)

**Calibration set (30):** first 30 unilateral patients by Case_ID with both ceT1 and hrT2:
VS_002 VS_003 VS_004 VS_006 VS_007 VS_008 VS_012 VS_014 VS_017 VS_020 VS_021 VS_022 VS_024 VS_025 VS_026
VS_027 VS_029 VS_033 VS_034 VS_037 VS_041 VS_042 VS_043 VS_044 VS_046 VS_047 VS_048 VS_050 VS_051 VS_052.
Bilateral (NF2) patients VS_010, VS_028, VS_036, VS_055, VS_097, VS_099, VS_136 are never in the calibration set.
**Test set:** all other analysed patients (75 ceT1, 74 hrT2; 68 / 67 in the dosimetry cohort).
Lists: `02_Results/site_calibration/split.csv`.

**Step 0 method:** recalibrated mask(t) = connected components (6-connectivity) of P ≥ t that overlap the final
pipeline mask; t ∈ {0.5, 0.4, 0.3, 0.2, 0.1, 0.05}; per output model (ceT1 Our_Model, Kujawa; hrT2 Our_Model, Kujawa,
Ensemble_Max). Threshold chosen on the calibration set only, by two criteria reported separately:
(a) maximum mean DSC; (b) median volume ratio (AI / reference) closest to 1.0.

**Primary endpoints (test set):** median recall; median volume ratio; mean DSC; median HD95; surrogate re-planned
true-target coverage (median, % plans ≥ 95 %, mean loss vs reference plan with TOST ± 5 points); brainstem Dmax
change (mean; TOST ± 1 Gy) — all test cases and original Green tier.
**Secondary:** NSD@1 mm; concordance tiers recomputed with the recalibrated contours of both models.
**Statistics:** paired Wilcoxon vs the uncalibrated (t = 0.5) contour of the same patients; bootstrap 95 % CI.
No expert grades exist for recalibrated contours (geometric and surrogate-dosimetric endpoints only).
