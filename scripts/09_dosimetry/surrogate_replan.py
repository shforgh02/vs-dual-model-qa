"""Surrogate re-planning: what would happen to the TRUE target and to the organs at risk if the
Gamma Knife plan had been conformed to the AI contour instead of the clinical contour?

Fixed-plan dosimetry (run_dosimetry.py) evaluates the AI contour under the clinical dose. It cannot
show under-dosage of tumour that the AI missed, because the clinical plan was made for the full
tumour. Re-planning in GammaPlan was not possible, so a patient-specific dose-falloff model is used:

  1. On the clinical RTDOSE grid, the delivered dose is modelled as a function of the signed distance
     to the clinical target surface, D(x) ~ f(d_ref(x)) (median dose per 0.5 mm distance bin,
     isotonic non-increasing fit). This captures each plan's own conformity and dose gradient.
  2. Validation: f(d_ref) is compared with the delivered dose (target coverage, dose in a -3..+10 mm
     shell, brainstem Dmax, cochlea Dmean).
  3. AI plan: the same patient-specific profile is placed around the AI contour, D_AI(x) = f(d_AI(x)),
     i.e. a plan of identical quality conformed to the AI contour. Reported: coverage, D95 and Dmin
     of the TRUE (reference) target, normal tissue inside the prescription isodose, brainstem Dmax
     and cochlea Dmean, each compared with the same model applied to the reference contour
     (model bias cancels in the difference).

Assumptions (state in the paper): isotropic falloff around the target (planners sculpt the dose
near the brainstem, so OAR estimates are approximate; see the validation columns), and equal plan
quality for AI and clinical targets.

Organs at risk are rasterised from the clinical RTSTRUCT of the T1+Gd planning series (brainstem;
the cochlea closest to the target), excluding PRV structures.

Usage:
  python surrogate_replan.py --cases-dir <run>/cases --included <02_Results/dosimetry/Dosimetry_PerCase_Included.csv>
                             --out <per-case.csv> [--cases VS_010 ...]
  python surrogate_replan.py --summarise <per-case.csv> --tiers <02_Results/triage/Dual_Model_Gate_Tiers_PerCase.csv>
                             --out-dir <02_Results/dosimetry>
"""
from __future__ import annotations

import argparse
import gc
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
from sklearn.isotonic import IsotonicRegression
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vsseg import cases, dosimetry, io, metrics, registration, stats  # noqa: E402
from vsseg.config import load_config  # noqa: E402
from run_dosimetry import geometry_matches, rtplan_prescription, same_physical_image, series_dirs  # noqa: E402

ARMS = {"ArmA_ceT1": ("Arm A (ceT1 MRI)", ["Our_Model", "Kujawa"]),
        "ArmB_hrT2": ("Arm B (T2 MRI)", ["Our_Model", "Kujawa", "Ensemble_Max"])}
BIN_MM, D_MIN, D_MAX = 0.5, -10.0, 20.0


# ----------------------------------------------------------------------------- geometry helpers
def signed_distance(mask: np.ndarray, sampling) -> np.ndarray:
    """mm; negative inside, positive outside (voxel-centre convention, same for all masks)."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return (distance_transform_edt(~mask, sampling=sampling) - distance_transform_edt(mask, sampling=sampling)).astype(np.float32)


def falloff_profile(sd: np.ndarray, dose: np.ndarray):
    edges = np.arange(D_MIN, D_MAX + BIN_MM, BIN_MM)
    idx = np.digitize(sd.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    idx, dv = idx[ok], dose.ravel()[ok]
    centres, med, w = [], [], []
    for b in np.unique(idx):
        v = dv[idx == b]
        centres.append(edges[b] + BIN_MM / 2)
        med.append(np.median(v))
        w.append(len(v))
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(centres, med, sample_weight=w)
    return lambda d: iso.predict(np.clip(np.asarray(d, dtype=float).ravel(), D_MIN, D_MAX)).reshape(np.shape(d))


def target_metrics(prefix: str, dose_model: np.ndarray, ref: np.ndarray, rx: float, vox_cc: float) -> dict:
    d = dose_model[ref]
    piv = dose_model >= rx
    tv, piv_cc, tv_piv = ref.sum() * vox_cc, piv.sum() * vox_cc, np.sum(piv & ref) * vox_cc
    return {f"{prefix}_TrueCov": float(np.mean(d >= rx) * 100.0) if d.size else np.nan,
            f"{prefix}_TrueD95": float(np.percentile(d, 5.0)) if d.size else np.nan,
            f"{prefix}_TrueDmin": float(d.min()) if d.size else np.nan,
            f"{prefix}_NormalTissue_in_PIV_cc": float(np.sum(piv & ~ref) * vox_cc),
            f"{prefix}_PIV_cc": float(piv_cc),
            f"{prefix}_TruePCI": float(tv_piv ** 2 / (tv * piv_cc)) if tv * piv_cc > 0 else 0.0}


def oar_metrics(prefix: str, dose_model: np.ndarray, oars: dict) -> dict:
    out = {}
    if "Brainstem" in oars:
        out[f"{prefix}_Brainstem_Dmax"] = float(dose_model[oars["Brainstem"]].max())
    if "Cochlea" in oars:
        out[f"{prefix}_Cochlea_Dmean"] = float(dose_model[oars["Cochlea"]].mean())
    return out


# ----------------------------------------------------------------------------- organs at risk
def is_brainstem(n: str) -> bool:
    n = n.lower().strip()
    return "prv" not in n and ("brainstem" in n or "brain stem" in n or n in {"bs", "braisntem"})


def is_cochlea(n: str) -> bool:
    n = n.lower().strip()
    return "prv" not in n and ("coch" in n)


def rasterise_oars(frame_dir: Path, ref_img: sitk.Image, names_files) -> dict:
    """{'Brainstem': sitk mask, 'Cochlea_<i>': ...} on the planning T1+Gd DICOM grid."""
    from rt_utils import RTStructBuilder

    rtss = next((f for f in frame_dir.glob("*.dcm") if "RTSS" in f.name.upper() or "RTSTRUCT" in f.name.upper()), None)
    if rtss is None:
        return {}
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for f in names_files:
            shutil.copy(f, tmp)
        shutil.copy(rtss, os.path.join(tmp, "RTSS.dcm"))
        rt = RTStructBuilder.create_from(dicom_series_path=tmp, rt_struct_path=os.path.join(tmp, "RTSS.dcm"))
        for roi in rt.get_roi_names():
            key = "Brainstem" if is_brainstem(roi) else (f"Cochlea_{roi}" if is_cochlea(roi) else
                                                       ("VS_ROI" if roi.lower().strip() in {"vs", "tum", "target"} else None))
            if key is None or (key == "Brainstem" and "Brainstem" in out):
                continue
            try:
                arr = np.transpose(rt.get_roi_mask_by_name(roi), (2, 0, 1)).astype(np.uint8)
            except Exception:
                continue
            m = sitk.GetImageFromArray(arr)
            m.CopyInformation(ref_img)
            out[key] = m
    return out


def series_files(folder: Path):
    reader = sitk.ImageSeriesReader()
    ids = reader.GetGDCMSeriesIDs(str(folder))
    sid = max(ids, key=lambda s: len(reader.GetGDCMSeriesFileNames(str(folder), s)))
    return reader.GetGDCMSeriesFileNames(str(folder), sid)


# ----------------------------------------------------------------------------- per case
MARGINS_MM = (0.0, 0.5, 1.0, 1.5)  # uniform expansion of the AI contour before (surrogate) planning


def prepare_case(cid, root, arm_dirs, include, cfg, cache_dir: Path | None = None, seed=42):
    """Dose grid, organs at risk, reference and AI masks on the dose grid (cached as .npz)."""
    cache = cache_dir / f"{cid}.npz" if cache_dir else None
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["meta"].item() | {k: z[k] for k in z.files if k != "meta"}
    dirs = series_dirs(root)
    t1c_key = next((k for k in dirs if "T1" in k and ("GD" in k or "CE" in k or "+" in k)), None)
    if t1c_key is None:
        return None
    frame_dir = dirs[t1c_key]
    dose_img, dose, vox_cc = dosimetry.read_rtdose(next(frame_dir.glob("*RTDOSE*.dcm")))
    rx, _ = rtplan_prescription(frame_dir)
    canonical = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), cid)))
    files = series_files(frame_dir)
    dicom_t1c = dosimetry.read_series(frame_dir)
    first_gt = sitk.ReadImage(str(next(iter(arm_dirs.values())) / f"{cid}_GT.nii.gz"))
    center = registration.tumor_physical_center(first_gt, sitk.GetArrayViewFromImage(first_gt) > 0)
    geo_ok = geometry_matches(canonical, dicom_t1c)
    ncc = 1.0 if geo_ok else same_physical_image(canonical, dicom_t1c, center)
    tfm = sitk.TranslationTransform(3) if (geo_ok or ncc >= 0.90) else \
        dosimetry.register_canonical_to_planning(dicom_t1c, canonical, center, seed=seed)
    sampling = tuple(float(v) for v in dose_img.GetSpacing()[::-1])  # (z, y, x)

    # organs at risk on the dose grid (already in the planning frame -> identity)
    oar_imgs = rasterise_oars(frame_dir, dicom_t1c, files)
    ident = sitk.TranslationTransform(3)
    arrays = {"dose": dose.astype(np.float32)}
    meta = {"Case_ID": cid, "Rx_Dose_Gy": rx, "Dose_Spacing_mm": "x".join(f"{v:.2f}" for v in dose_img.GetSpacing()),
            "sampling": sampling, "vox_cc": vox_cc}
    gt_g75 = dosimetry.mask_to_dose_grid(first_gt, dose_img, tfm)[1]
    zc = np.array(np.nonzero(gt_g75)).mean(axis=1) if gt_g75.any() else None
    if "Brainstem" in oar_imgs:
        bs = dosimetry.mask_to_dose_grid(oar_imgs["Brainstem"], dose_img, ident)[1]
        if bs.any():
            arrays["oar_Brainstem"] = bs
    best = None
    for k, img in oar_imgs.items():
        if k.startswith("Cochlea_"):
            m = dosimetry.mask_to_dose_grid(img, dose_img, ident)[1]
            if m.any() and zc is not None:
                dist = np.linalg.norm((np.array(np.nonzero(m)).mean(axis=1) - zc) * np.array(sampling))
                if best is None or dist < best[0]:
                    best = (dist, m)
    if best is not None:
        arrays["oar_Cochlea"] = best[1]
    if "VS_ROI" in oar_imgs and zc is not None:  # QC: RTSTRUCT rasterisation vs pipeline reference
        vs = dosimetry.mask_to_dose_grid(oar_imgs["VS_ROI"], dose_img, ident)[1]
        if vs.any():
            meta["QC_VSROI_vs_Ref_Centroid_mm"] = float(np.linalg.norm(
                (np.array(np.nonzero(vs)).mean(axis=1) - zc) * np.array(sampling)))
    arms = []
    for arm_tag, cdir in arm_dirs.items():
        arm_name, models = ARMS[arm_tag]
        if cid not in include.get(arm_name, set()):
            continue
        arms.append(arm_tag)
        arrays[f"{arm_tag}__ref"] = dosimetry.mask_to_dose_grid(
            sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz")), dose_img, tfm)[1]
        for m in models:
            f_ai = cdir / f"{cid}_{m}_Final.nii.gz"
            if f_ai.exists():
                arrays[f"{arm_tag}__{m}"] = dosimetry.mask_to_dose_grid(sitk.ReadImage(str(f_ai)), dose_img, tfm)[1]
    meta["arms"] = arms
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, meta=np.array(meta, dtype=object), **arrays)
    return meta | arrays


def analyse_case(P: dict, margins=MARGINS_MM) -> list[dict]:
    """Rows (one per sequence) of delivered, reference-plan and AI-plan metrics (AI plan with margins)."""
    dose, rx, vox_cc, sampling = P["dose"], P["Rx_Dose_Gy"], P["vox_cc"], tuple(P["sampling"])
    oars = {k[4:]: P[k].astype(bool) for k in P if isinstance(k, str) and k.startswith("oar_")}
    base = {"Case_ID": P["Case_ID"], "Rx_Dose_Gy": rx, "Dose_Spacing_mm": P["Dose_Spacing_mm"],
            "Has_Brainstem": int("Brainstem" in oars), "Has_Cochlea": int("Cochlea" in oars),
            "QC_VSROI_vs_Ref_Centroid_mm": P.get("QC_VSROI_vs_Ref_Centroid_mm", np.nan)}
    rows = []
    pad = int(np.ceil((D_MAX + 1.0) / min(sampling))) + 1
    for arm_tag in list(P["arms"]):
        arm_name, models = ARMS[arm_tag]
        ref_full = P[f"{arm_tag}__ref"].astype(bool)
        row = dict(base, Arm=arm_name)
        row.update(target_metrics("Delivered", dose, ref_full, rx, vox_cc))
        row.update(oar_metrics("Delivered", dose, oars))
        # Crop to the union of reference, AI masks and cochlea + (D_MAX + 1) mm. Every voxel within D_MAX of any
        # contour lies inside the crop and the falloff model is constant (< Rx) beyond D_MAX, so all model
        # metrics are identical to the full grid at a fraction of the memory.
        ais_full = {m: P[f"{arm_tag}__{m}"].astype(bool) for m in models if f"{arm_tag}__{m}" in P}
        sl, _ = metrics.bbox_slices(ref_full, *ais_full.values(), *[oars[k] for k in ("Cochlea",) if k in oars],
                                    margin=pad)
        d_c, ref = dose[sl], ref_full[sl]
        oars_c = {k: v[sl] for k, v in oars.items() if v[sl].any()}
        sd_ref = signed_distance(ref, sampling)
        f = falloff_profile(sd_ref, d_c)
        model_ref = f(sd_ref).astype(np.float32)
        f_far = float(f(np.array([D_MAX]))[0])  # model dose beyond the crop
        shell = (sd_ref >= -3) & (sd_ref <= 10)  # validation of the surrogate against the delivered dose
        row["Val_Shell_MAE_Gy"] = float(np.mean(np.abs(d_c[shell] - model_ref[shell])))
        row["Val_Shell_MAE_pctRx"] = 100.0 * row["Val_Shell_MAE_Gy"] / rx

        def oar_model(prefix, model_dose):
            out = oar_metrics(prefix, model_dose, oars_c)
            for k, col in (("Brainstem", "Brainstem_Dmax"), ("Cochlea", "Cochlea_Dmean")):
                if k in oars and k not in oars_c:
                    out[f"{prefix}_{col}"] = f_far
                elif k == "Cochlea" and k in oars and oars_c[k].sum() < oars[k].sum():  # partial cochlea (rare)
                    n_in, n_all = oars_c[k].sum(), oars[k].sum()
                    out[f"{prefix}_{col}"] = (out[f"{prefix}_{col}"] * n_in + f_far * (n_all - n_in)) / n_all
            return out

        row.update(target_metrics("ModelRef", model_ref, ref, rx, vox_cc))
        row.update(oar_model("ModelRef", model_ref))
        for k in ("Brainstem", "Cochlea"):
            if k in oars:
                row[f"Ref_to_{k}_mm"] = float(sd_ref[oars_c[k]].min()) if k in oars_c else np.nan
        for m, ai_full in ais_full.items():
            ai = ai_full[sl]
            sd_ai = signed_distance(ai, sampling)
            for mg in margins:
                tag = f"{m}_AIPlan" if mg == 0 else f"{m}_AIPlan_m{mg:g}"
                model_ai = f(sd_ai - mg).astype(np.float32)
                row.update(target_metrics(tag, model_ai, ref, rx, vox_cc))
                row.update(oar_model(tag, model_ai))
            for k in ("Brainstem", "Cochlea"):
                if k in oars:
                    row[f"{m}_AI_to_{k}_mm"] = float(sd_ai[oars_c[k]].min()) if (ai.any() and k in oars_c) else np.nan
                    row[f"{m}_AI_overlaps_{k}_cc"] = float(np.sum(ai_full & oars[k]) * vox_cc)
        rows.append(row)
    return rows


def run(args, cfg):
    inc = pd.read_csv(args.included)
    include = {a: set(g.Case_ID) for a, g in inc.groupby("Arm")}
    patients = dosimetry.build_patient_cache(cfg.path("private.dicom_root"))
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    out_csv = Path(args.out)
    done = set(pd.read_csv(out_csv)["Case_ID"]) if out_csv.exists() else set()
    all_cases = sorted(set().union(*include.values()))
    if args.cases:
        all_cases = [c for c in all_cases if c in set(args.cases)]
    for cid in tqdm(all_cases, desc="Surrogate re-planning"):
        if cid in done:
            continue
        root = patients.get(cases.case_uid(cid))
        arm_dirs = {t: Path(args.cases_dir) / t / cid for t in ARMS
                    if (Path(args.cases_dir) / t / cid / f"{cid}_GT.nii.gz").exists()}
        if root is None or not arm_dirs:
            continue
        try:
            P = prepare_case(cid, root, arm_dirs, include, cfg, cache_dir)
            rows = analyse_case(P) if P is not None else []
        except Exception as exc:
            print(f"\n[{cid}] FAILED: {exc!r}")
            continue
        if rows:  # rewrite with the union of columns (OAR columns are case-specific)
            new = pd.DataFrame(rows)
            if out_csv.exists():
                new = pd.concat([pd.read_csv(out_csv), new], ignore_index=True)
            new.to_csv(out_csv, index=False)
        gc.collect()


# ----------------------------------------------------------------------------- summary
def summarise(per_case: Path, tiers_csv: Path, out_dir: Path):
    df = pd.read_csv(per_case)
    tiers = pd.read_csv(tiers_csv)[["Arm", "Case_ID", "Gate_Tier"]]
    df = df.merge(tiers, on=["Arm", "Case_ID"], how="left")
    val = []
    for arm, s in df.groupby("Arm"):
        r = {"Arm": arm, "N": len(s), "Shell_MAE_pctRx_median": s.Val_Shell_MAE_pctRx.median()}
        for k, lab in (("TrueCov", "Coverage"), ("TrueD95", "D95"), ("Brainstem_Dmax", "Brainstem_Dmax"),
                       ("Cochlea_Dmean", "Cochlea_Dmean")):
            ba = stats.bland_altman(s[f"ModelRef_{k}"], s[f"Delivered_{k}"])
            r.update({f"{lab}_n": ba["n"], f"{lab}_bias": ba["bias"], f"{lab}_LoA_low": ba["loa_low"],
                      f"{lab}_LoA_high": ba["loa_high"]})
        val.append(r)
    pd.DataFrame(val).to_csv(out_dir / "Surrogate_Replan_Validation.csv", index=False)

    rows = []
    margins = {"TrueCov": 5.0, "TrueD95": 1.0, "Brainstem_Dmax": 1.0, "Cochlea_Dmean": 0.5}
    for arm, s_arm in df.groupby("Arm"):
        models = [c[: -len("_AIPlan_TrueCov")] for c in s_arm.columns if c.endswith("_AIPlan_TrueCov")]
        for tier in ["ALL", "Tier 1: Green", "Tier 2: Yellow", "Tier 3: Red"]:
            s = s_arm if tier == "ALL" else s_arm[s_arm.Gate_Tier == tier]
            for m in models:
                for k, margin in margins.items():
                    a, b = s.get(f"{m}_AIPlan_{k}"), s.get(f"ModelRef_{k}")
                    if a is None or b is None or a.notna().sum() < 3:
                        continue
                    t = stats.tost_paired(a, b, margin)
                    rows.append({"Arm": arm, "Tier": tier, "Model": m, "Metric": k, "N": t["n"],
                                 "AIPlan_median": float(a.median()), "RefPlan_median": float(b.median()),
                                 "Mean_diff": t["mean_diff"], "Median_diff": float((a - b).median()),
                                 "CI90_low": t["ci_low"], "CI90_high": t["ci_high"], "Margin": margin,
                                 "Equivalent": t["equivalent"],
                                 "Pct_cases_TrueCov_below_90": float(100 * (a < 90).mean()) if k == "TrueCov" else np.nan})
    pd.DataFrame(rows).to_csv(out_dir / "Surrogate_Replan_By_Tier.csv", index=False)
    print(f"-> {out_dir / 'Surrogate_Replan_By_Tier.csv'}")

    # uniform-margin trade-off: true-target coverage vs normal tissue / OAR dose
    mrows = []
    for arm, s_arm in df.groupby("Arm"):
        models = [c[: -len("_AIPlan_TrueCov")] for c in s_arm.columns if c.endswith("_AIPlan_TrueCov")]
        for tier in ["ALL", "Tier 1: Green", "Tier 2: Yellow", "Tier 3: Red"]:
            s = s_arm if tier == "ALL" else s_arm[s_arm.Gate_Tier == tier]
            for m in models:
                for mg in MARGINS_MM:
                    tag = f"{m}_AIPlan" if mg == 0 else f"{m}_AIPlan_m{mg:g}"
                    if f"{tag}_TrueCov" not in s:
                        continue
                    cov, d95 = s[f"{tag}_TrueCov"], s[f"{tag}_TrueD95"]
                    t = stats.tost_paired(cov, s["ModelRef_TrueCov"], 5.0)
                    nt = s[f"{tag}_NormalTissue_in_PIV_cc"] - s["ModelRef_NormalTissue_in_PIV_cc"]
                    r = {"Arm": arm, "Tier": tier, "Model": m, "Margin_mm": mg, "N": int(cov.notna().sum()),
                         "TrueCov_median": cov.median(), "Pct_TrueCov_ge95": 100 * (cov >= 95).mean(),
                         "Pct_TrueCov_ge90": 100 * (cov >= 90).mean(),
                         "dTrueCov_mean": t["mean_diff"], "dTrueCov_CI90_low": t["ci_low"],
                         "dTrueCov_CI90_high": t["ci_high"], "TrueCov_equivalent_5pts": t["equivalent"],
                         "dTrueD95_median_Gy": (d95 - s["ModelRef_TrueD95"]).median(),
                         "TruePCI_median": s[f"{tag}_TruePCI"].median(), "RefPlan_TruePCI_median": s["ModelRef_TruePCI"].median(),
                         "dNormalTissue_PIV_cc_median": nt.median(),
                         "NormalTissue_PIV_ratio_median": (s[f"{tag}_NormalTissue_in_PIV_cc"] /
                                                           s["ModelRef_NormalTissue_in_PIV_cc"].replace(0, np.nan)).median()}
                    for o in ("Brainstem_Dmax", "Cochlea_Dmean"):
                        if f"{tag}_{o}" in s:
                            d = (s[f"{tag}_{o}"] - s[f"ModelRef_{o}"]).dropna()
                            r[f"d{o}_mean_Gy"] = d.mean()
                            r[f"d{o}_median_Gy"] = d.median()
                            r[f"Pct_d{o}_gt2Gy"] = 100 * (d > 2).mean() if len(d) else np.nan
                    mrows.append(r)
    pd.DataFrame(mrows).to_csv(out_dir / "Surrogate_Replan_Margins.csv", index=False)
    print(f"-> {out_dir / 'Surrogate_Replan_Margins.csv'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases-dir")
    ap.add_argument("--included")
    ap.add_argument("--out")
    ap.add_argument("--cases", nargs="*", default=None)
    ap.add_argument("--cache-dir", default=None, help="cache of dose grids and masks (.npz per case)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--summarise", default=None)
    ap.add_argument("--tiers", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--model-variants", nargs="*", default=None,
                    help="also evaluate <cid>_<Model>_<variant>_Final.nii.gz masks (e.g. site-calibrated contours)")
    args = ap.parse_args(argv)
    if args.model_variants:  # extend the model list of every arm (original models are kept)
        for tag, (name, models) in list(ARMS.items()):
            ARMS[tag] = (name, models + [f"{m}_{v}" for m in models for v in args.model_variants])
    if args.summarise:
        summarise(Path(args.summarise), Path(args.tiers), Path(args.out_dir))
        return
    cfg = load_config(args.config)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg.runtime.get("sitk_threads", 8)))
    run(args, cfg)


if __name__ == "__main__":
    main()
