"""Step 0 of the site-calibration experiment: recalibrate the probability threshold of the selected tumour.

Recalibrated mask(t) = connected components (6-connectivity) of P >= t that overlap the final pipeline mask
(the same tumour grows or shrinks; no new components). t in {0.5, 0.4, 0.3, 0.2, 0.1, 0.05}; t = 0.5 reproduces
the final mask exactly (checked). The threshold is chosen per output model on the CALIBRATION patients only
(`<results_dir>/site_calibration/split.csv`) by (a) maximum mean DSC ("DSCopt") and (b) median volume ratio
closest to 1.0 ("VolMatch"); both are reported on the TEST patients. The split and both criteria were fixed before
any result was computed (see Supplementary Methods S1.12 of the paper).

Stages
  grid        metrics for every arm x case x model x t                 -> threshold_PerCase.csv
  choose      chosen t per model and criterion (calibration set)        -> threshold_Chosen.csv
  write       recalibrated masks for the chosen t, all patients, written to a mirror case tree for
              surrogate re-planning (masks named <cid>_<Model>_<crit>_Final.nii.gz)
  concordance inter-model agreement and tiers with recalibrated contours -> threshold_Concordance.csv
  summarise   test-set comparison incl. surrogate dosimetry              -> threshold_Summary*.csv
              (_Geometry, _Tiers, _Tier_Accuracy, _Dosimetry with paired Wilcoxon vs the uncalibrated
              contour, and the exploratory _vs_Margins: recalibrated contour vs uniform margins)

Usage: python threshold_calibration.py <stage> [--config ...]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import label
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import cases, io, metrics, stats, triage  # noqa: E402
from vsseg.config import load_config  # noqa: E402

T_GRID = (0.5, 0.4, 0.3, 0.2, 0.1, 0.05)
CRITERIA = ("DSCopt", "VolMatch")
ARMS = {"ArmA_ceT1": dict(name=cases.ARM_A, img="external.arma_images", our="predictions.our_arma",
                          kuj="predictions.kuj_arma", t2=False, models=["Our_Model", "Kujawa"]),
        "ArmB_hrT2": dict(name=cases.ARM_B, img="external.armb_images", our="predictions.our_armb",
                          kuj="predictions.kuj_armb", t2=True, models=["Our_Model", "Kujawa", "Ensemble_Max"])}
PAD_MM = 30.0
# Folders are set from config/paths.yaml in main(): outputs.results_dir and outputs.work_dir.
RESULTS = RES = WORK = FINAL_CASES = TREE = None
KEEP = ["DSC", "HD95_mm", "NSD_1mm_pct", "Recall_TPR", "Precision_PPV", "Vol_Pred_cc", "Vol_GT_cc"]


def load_case(cfg, tag: str, cid: str):
    """(probability maps on the final work grid, final masks, reference, spacing, reference image)."""
    arm = ARMS[tag]
    cdir = FINAL_CASES / tag / cid
    gt_img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
    mri_img = sitk.ReadImage(str(io.find_case_file(cfg.path(arm["img"]), cid)))
    p_our = io.load_probability_map_sitk(cfg.path(arm["our"]), cid, mri_img)
    p_kuj = io.load_probability_map_sitk(cfg.path(arm["kuj"]), cid, mri_img)
    if arm["t2"]:   # exactly as run_external_pipeline: resample onto the ceT1 grid with the saved transform
        t1c = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), cid)))
        tfm = sitk.ReadTransform(str(cdir / f"{cid}_T2_to_T1c.tfm"))
        p_our, p_kuj = io.resample_like(p_our, t1c, tfm), io.resample_like(p_kuj, t1c, tfm)
    p = {"Our_Model": io.to_xyz(p_our), "Kujawa": io.to_xyz(p_kuj)}
    if arm["t2"]:
        p["Ensemble_Max"] = np.maximum(p["Our_Model"], p["Kujawa"])
    final = {m: (io.to_xyz(sitk.ReadImage(str(cdir / f"{cid}_{m}_Final.nii.gz")), np.uint8) > 0) for m in arm["models"]}
    gt = io.to_xyz(gt_img, np.uint8) > 0
    return p, final, gt, np.array(gt_img.GetSpacing(), dtype=np.float64), gt_img


def recalibrate(p: np.ndarray, final: np.ndarray, t: float, sl) -> tuple[np.ndarray, bool]:
    """Components of P >= t (inside the crop) that overlap the final mask; flag if they touch the crop border."""
    out = np.zeros_like(final)
    if not final.any():
        return out, False
    lab, _ = label(p[sl] >= t)
    ids = np.unique(lab[final[sl]])
    ids = ids[ids > 0]
    sub = np.isin(lab, ids)
    border = bool(sub[0].any() or sub[-1].any() or sub[:, 0].any() or sub[:, -1].any() or sub[:, :, 0].any()
                  or sub[:, :, -1].any())
    out[sl] = sub
    return out, border


def crop_of(final: dict, gt: np.ndarray, spacing):
    pad = int(np.ceil(PAD_MM / float(np.min(spacing))))
    sl, _ = metrics.bbox_slices(gt, *final.values(), margin=pad)
    return sl


def stage_grid(cfg):
    rows = []
    for tag in ARMS:
        cids = sorted(d.name for d in (FINAL_CASES / tag).iterdir() if (d / f"{d.name}_GT.nii.gz").exists())
        for cid in tqdm(cids, desc=tag, mininterval=5):
            p, final, gt, sp, _ = load_case(cfg, tag, cid)
            sl = crop_of(final, gt, sp)
            surf = metrics.Surface(gt.astype(np.uint8), sp)
            for m in ARMS[tag]["models"]:
                for t in T_GRID:
                    mk, border = recalibrate(p[m], final[m], t, sl)
                    if t == 0.5 and not np.array_equal(mk, final[m]):
                        raise SystemExit(f"t=0.5 does not reproduce the final mask: {tag} {cid} {m}")
                    r = metrics.full_metrics(mk.astype(np.uint8), gt.astype(np.uint8), sp, surf)
                    rows.append({"Arm": ARMS[tag]["name"], "Case_ID": cid, "Model": m, "t": t,
                                 "Touches_crop_border": int(border), **{k: r[k] for k in KEEP}})
    df = pd.DataFrame(rows)
    df["Vol_ratio"] = df.Vol_Pred_cc / df.Vol_GT_cc
    df.to_csv(RES / "threshold_PerCase.csv", index=False)
    print(len(df), "rows; t=0.5 reproduced every final mask")


def stage_choose():
    df = pd.read_csv(RES / "threshold_PerCase.csv").merge(pd.read_csv(RES / "split.csv")[["Arm", "Case_ID", "Set"]],
                                                         on=["Arm", "Case_ID"])
    cal = df[df.Set == "calibration"]
    rows = []
    for (arm, m), s in cal.groupby(["Arm", "Model"]):
        g = s.groupby("t").agg(DSC_mean=("DSC", "mean"), VolRatio_median=("Vol_ratio", "median"))
        rows.append({"Arm": arm, "Model": m, "Criterion": "DSCopt", "t": float(g.DSC_mean.idxmax()),
                     "Calib_DSC_mean": g.DSC_mean.max(), "Calib_VolRatio_median": g.VolRatio_median[g.DSC_mean.idxmax()]})
        tv = float((g.VolRatio_median - 1.0).abs().idxmin())
        rows.append({"Arm": arm, "Model": m, "Criterion": "VolMatch", "t": tv,
                     "Calib_DSC_mean": g.DSC_mean[tv], "Calib_VolRatio_median": g.VolRatio_median[tv]})
    ch = pd.DataFrame(rows)
    ch.to_csv(RES / "threshold_Chosen.csv", index=False)
    print(ch.round(3).to_string(index=False))


def chosen_t():
    ch = pd.read_csv(RES / "threshold_Chosen.csv")
    tag_of = {v["name"]: k for k, v in ARMS.items()}
    return {(tag_of[r.Arm], r.Model, r.Criterion): float(r.t) for r in ch.itertuples()}


def stage_write(cfg):
    tsel = chosen_t()
    for tag in ARMS:
        cids = sorted(d.name for d in (FINAL_CASES / tag).iterdir() if (d / f"{d.name}_GT.nii.gz").exists())
        for cid in tqdm(cids, desc=f"write {tag}", mininterval=5):
            p, final, gt, sp, gt_img = load_case(cfg, tag, cid)
            sl = crop_of(final, gt, sp)
            out = TREE / tag / cid
            out.mkdir(parents=True, exist_ok=True)
            src = FINAL_CASES / tag / cid
            shutil.copy2(src / f"{cid}_GT.nii.gz", out / f"{cid}_GT.nii.gz")
            if ARMS[tag]["t2"]:
                shutil.copy2(src / f"{cid}_T2_to_T1c.tfm", out / f"{cid}_T2_to_T1c.tfm")
            for m in ARMS[tag]["models"]:
                shutil.copy2(src / f"{cid}_{m}_Final.nii.gz", out / f"{cid}_{m}_Final.nii.gz")  # baseline
                for crit in CRITERIA:
                    mk, _ = recalibrate(p[m], final[m], tsel[(tag, m, crit)], sl)
                    sitk.WriteImage(io.from_xyz(mk.astype(np.uint8), gt_img, is_mask=True),
                                    str(out / f"{cid}_{m}_{crit}_Final.nii.gz"), True)
    print("masks ->", TREE)


def stage_concordance():
    rows = []
    for tag in ARMS:
        for cdir in tqdm(sorted((TREE / tag).iterdir()), desc=f"concordance {tag}", mininterval=5):
            cid = cdir.name
            img = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
            sp = np.array(img.GetSpacing(), dtype=np.float64)
            for crit in CRITERIA:
                a = io.to_xyz(sitk.ReadImage(str(cdir / f"{cid}_Our_Model_{crit}_Final.nii.gz")), np.uint8)
                b = io.to_xyz(sitk.ReadImage(str(cdir / f"{cid}_Kujawa_{crit}_Final.nii.gz")), np.uint8)
                c = metrics.inter_model_concordance(a, b, sp)
                rows.append({"Arm": ARMS[tag]["name"], "Case_ID": cid, "Criterion": crit, **c,
                             "Gate_Tier": triage.concordance_tier(c["DualModel_DSC_inter"], c["DualModel_HD95_inter_mm"])})
    pd.DataFrame(rows).to_csv(RES / "threshold_Concordance.csv", index=False)
    print("concordance done")


def stage_summarise():
    split = pd.read_csv(RES / "split.csv")
    df = pd.read_csv(RES / "threshold_PerCase.csv").merge(split[["Arm", "Case_ID", "Set"]], on=["Arm", "Case_ID"])
    test = df[df.Set == "test"]
    tsel = pd.read_csv(RES / "threshold_Chosen.csv")
    rows = []
    for r in tsel.itertuples():
        base = test[(test.Arm == r.Arm) & (test.Model == r.Model) & (test.t == 0.5)].set_index("Case_ID")
        new = test[(test.Arm == r.Arm) & (test.Model == r.Model) & (test.t == r.t)].set_index("Case_ID").loc[base.index]
        w = stats.paired_wilcoxon(new.DSC, base.DSC)
        wr = stats.paired_wilcoxon(new.Recall_TPR, base.Recall_TPR)
        rows.append({"Arm": r.Arm, "Model": r.Model, "Criterion": r.Criterion, "t": r.t, "Test_n": len(base),
                     "Recall_median_base": base.Recall_TPR.median(), "Recall_median_new": new.Recall_TPR.median(),
                     "Recall_p": wr["p"],
                     "Precision_median_base": base.Precision_PPV.median(), "Precision_median_new": new.Precision_PPV.median(),
                     "VolRatio_median_base": base.Vol_ratio.median(), "VolRatio_median_new": new.Vol_ratio.median(),
                     "DSC_mean_base": 100 * base.DSC.mean(), "DSC_mean_new": 100 * new.DSC.mean(),
                     "dDSC_mean": 100 * w["mean_diff"],
                     **dict(zip(("dDSC_CI95_low", "dDSC_CI95_high"),
                                [100 * v for v in stats.bootstrap_ci((new.DSC - base.DSC).values)])),
                     "DSC_p": w["p"],
                     "dRecall_mean": (new.Recall_TPR - base.Recall_TPR).mean(),
                     **dict(zip(("dRecall_CI95_low", "dRecall_CI95_high"),
                                stats.bootstrap_ci((new.Recall_TPR - base.Recall_TPR).values))),
                     "HD95_p": stats.paired_wilcoxon(new.HD95_mm, base.HD95_mm)["p"],
                     "HD95_median_base": base.HD95_mm.median(), "HD95_median_new": new.HD95_mm.median(),
                     "NSD_median_base": base.NSD_1mm_pct.median(), "NSD_median_new": new.NSD_1mm_pct.median(),
                     "Border_touch_n": int(new.Touches_crop_border.sum())})
    pd.DataFrame(rows).to_csv(RES / "threshold_Summary_Geometry.csv", index=False)

    # concordance tiers on the test set (original vs recalibrated)
    tiers0 = pd.read_csv(RESULTS / "triage" / "Dual_Model_Gate_Tiers_PerCase.csv")[["Arm", "Case_ID", "Gate_Tier"]]
    conc = pd.read_csv(RES / "threshold_Concordance.csv").merge(split[["Arm", "Case_ID", "Set"]], on=["Arm", "Case_ID"])
    conc = conc[conc.Set == "test"]
    trows = []
    for (arm, crit), s in conc.groupby(["Arm", "Criterion"]):
        t0 = tiers0[(tiers0.Arm == arm) & tiers0.Case_ID.isin(s.Case_ID)]
        for tier in triage.TIERS:
            trows.append({"Arm": arm, "Criterion": crit, "Tier": tier, "Original_n": int((t0.Gate_Tier == tier).sum()),
                          "Recalibrated_n": int((s.Gate_Tier == tier).sum())})
    pd.DataFrame(trows).to_csv(RES / "threshold_Summary_Tiers.csv", index=False)

    # surrogate dosimetry (test patients in the dosimetry cohort)
    sp = RES / "threshold_Surrogate_PerCase.csv"
    if sp.exists():
        new = pd.read_csv(sp).merge(tiers0.rename(columns={"Gate_Tier": "Orig_Tier"}), on=["Arm", "Case_ID"])
        drows = []
        for arm, s_arm in new.groupby("Arm"):
            for tier in ("ALL", triage.GREEN):
                s = s_arm if tier == "ALL" else s_arm[s_arm.Orig_Tier == tier]
                for m in ARMS["ArmA_ceT1" if "ceT1" in arm else "ArmB_hrT2"]["models"]:
                    for crit in ("base",) + CRITERIA:
                        tag = f"{m}_AIPlan" if crit == "base" else f"{m}_{crit}_AIPlan"
                        cov = s[f"{tag}_TrueCov"]
                        t = stats.tost_paired(cov, s["ModelRef_TrueCov"], 5.0)
                        r = {"Arm": arm, "Tier": tier, "Model": m, "Contour": crit, "N": int(cov.notna().sum()),
                             "TrueCov_median": cov.median(), "Pct_TrueCov_ge95": 100 * (cov >= 95).mean(),
                             "dTrueCov_mean": t["mean_diff"], "dTrueCov_CI90_low": t["ci_low"],
                             "dTrueCov_CI90_high": t["ci_high"], "TrueCov_equivalent_5pts": t["equivalent"],
                             "TruePCI_median": s[f"{tag}_TruePCI"].median(),
                             "NormalTissue_PIV_cc_median": s[f"{tag}_NormalTissue_in_PIV_cc"].median()}
                        if f"{tag}_Brainstem_Dmax" in s:
                            d = (s[f"{tag}_Brainstem_Dmax"] - s["ModelRef_Brainstem_Dmax"]).dropna()
                            tb = stats.tost_paired(s[f"{tag}_Brainstem_Dmax"], s["ModelRef_Brainstem_Dmax"], 1.0)
                            r.update({"dBrainstem_Dmax_mean_Gy": d.mean(), "Pct_dBrainstem_gt2Gy": 100 * (d > 2).mean(),
                                      "Brainstem_equivalent_1Gy": tb["equivalent"]})
                        if crit != "base":   # pre-specified paired test: calibrated vs uncalibrated contour
                            b0 = f"{m}_AIPlan"
                            for q, lab in (("TrueCov", "TrueCov"), ("Brainstem_Dmax", "Brainstem"),
                                           ("NormalTissue_in_PIV_cc", "NormalTissue")):
                                w = stats.paired_wilcoxon(s[f"{tag}_{q}"], s[f"{b0}_{q}"])
                                lo, hi = stats.bootstrap_ci((s[f"{tag}_{q}"] - s[f"{b0}_{q}"]).values)
                                r.update({f"vsBase_{lab}_n": w["n"], f"vsBase_{lab}_mean_diff": w["mean_diff"],
                                          f"vsBase_{lab}_CI95_low": lo, f"vsBase_{lab}_CI95_high": hi,
                                          f"vsBase_{lab}_p": w["p"]})
                        drows.append(r)
        pd.DataFrame(drows).to_csv(RES / "threshold_Summary_Dosimetry.csv", index=False)

        # exploratory: recalibrated contour vs a uniform margin on the uncalibrated contour (same patients)
        mrows = []
        for arm, s_arm in new.groupby("Arm"):
            for tier in ("ALL", triage.GREEN):
                s = s_arm if tier == "ALL" else s_arm[s_arm.Orig_Tier == tier]
                for m in ARMS["ArmA_ceT1" if "ceT1" in arm else "ArmB_hrT2"]["models"]:
                    for crit in ("base",) + CRITERIA:
                        for mm, suf in ((0.0, ""), (0.5, "_m0.5"), (1.0, "_m1"), (1.5, "_m1.5")):
                            tag = (f"{m}_AIPlan" if crit == "base" else f"{m}_{crit}_AIPlan") + suf
                            if f"{tag}_TrueCov" not in s:
                                continue
                            cov = s[f"{tag}_TrueCov"]
                            db = (s[f"{tag}_Brainstem_Dmax"] - s["ModelRef_Brainstem_Dmax"]).dropna()
                            dc = (s[f"{tag}_Cochlea_Dmean"] - s["ModelRef_Cochlea_Dmean"]).dropna()
                            mrows.append({"Arm": arm, "Tier": tier, "Model": m, "Contour": crit, "Margin_mm": mm,
                                          "N": int(cov.notna().sum()), "TrueCov_median": cov.median(),
                                          "Pct_TrueCov_ge95": 100 * (cov >= 95).mean(),
                                          "dTrueCov_mean": (cov - s["ModelRef_TrueCov"]).mean(),
                                          "NormalTissue_PIV_cc_median": s[f"{tag}_NormalTissue_in_PIV_cc"].median(),
                                          "dBrainstem_Dmax_mean_Gy": db.mean(), "Pct_dBrainstem_gt2Gy": 100 * (db > 2).mean(),
                                          "dCochlea_Dmean_mean_Gy": dc.mean()})
        pd.DataFrame(mrows).to_csv(RES / "threshold_Summary_vs_Margins.csv", index=False)

    # does the gate still separate accuracy after recalibration? (test set, our model, recalibrated contour)
    arows = []
    for (arm, crit), s in conc.groupby(["Arm", "Criterion"]):
        t_ours = tsel[(tsel.Arm == arm) & (tsel.Model == "Our_Model") & (tsel.Criterion == crit)].t.iloc[0]
        g = test[(test.Arm == arm) & (test.Model == "Our_Model")]
        g0 = g[g.t == 0.5].set_index("Case_ID")
        g1 = g[g.t == t_ours].set_index("Case_ID")
        t0 = tiers0[tiers0.Arm == arm].set_index("Case_ID").Gate_Tier
        s = s.set_index("Case_ID")
        for tier in triage.TIERS:
            ids0 = [c for c in s.index if t0.get(c) == tier]
            ids1 = list(s.index[s.Gate_Tier == tier])
            arows.append({"Arm": arm, "Criterion": crit, "Tier": tier,
                          "Original_n": len(ids0), "Original_OurDSC_mean": 100 * g0.loc[ids0].DSC.mean(),
                          "Original_OurRecall_median": g0.loc[ids0].Recall_TPR.median(),
                          "Recalibrated_n": len(ids1), "Recalibrated_OurDSC_mean": 100 * g1.loc[ids1].DSC.mean(),
                          "Recalibrated_OurRecall_median": g1.loc[ids1].Recall_TPR.median(),
                          "Moved_from_Green": int(sum(t0.get(c) == triage.GREEN for c in ids1)) if tier != triage.GREEN
                          else np.nan})
    pd.DataFrame(arows).to_csv(RES / "threshold_Summary_Tier_Accuracy.csv", index=False)
    print("summaries ->", RES)


def set_paths(cfg):
    """Result and work folders from config/paths.yaml (outputs.results_dir, outputs.work_dir)."""
    global RESULTS, RES, WORK, FINAL_CASES, TREE
    RESULTS = cfg.path("outputs.results_dir")
    RES = RESULTS / "site_calibration"
    WORK = cfg.path("outputs.work_dir")
    FINAL_CASES = WORK / "final" / "cases"
    TREE = WORK / "site_calibration" / "threshold" / "cases"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["grid", "choose", "write", "concordance", "summarise"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    set_paths(cfg)
    RES.mkdir(parents=True, exist_ok=True)
    {"grid": lambda: stage_grid(cfg), "choose": stage_choose, "write": lambda: stage_write(cfg),
     "concordance": stage_concordance, "summarise": stage_summarise}[args.stage]()


if __name__ == "__main__":
    main()
