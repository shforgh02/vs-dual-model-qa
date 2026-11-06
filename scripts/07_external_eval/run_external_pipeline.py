"""External evaluation (Arm A ceT1, Arm B hrT2): post-processing, geometry, QA features.

One pass per case:
  load MRI + calibrated reference + nnU-Net probabilities (ours, Kujawa; hrT2 also Ensemble Max)
  -> hrT2 only: rigid T2 -> ceT1 registration, everything resampled onto the ceT1 grid
  -> candidate selection (Raw, LCC, IPM, gate tau=0.20, Top-1, Top-2, bilateral target)
  -> final mask, then 3D boundary recovery
  -> metrics for every strategy, dual-model concordance, 24 QA features on the final mask
  -> masks + transforms written to <work_dir>/<run>/cases/<arm>/<case>/

Modes
  legacy  reproduces Script.ipynb (2026-09-20): surface sub-sampling (1,200 pts), GT-overlap
          bilateral rule, VS_002 Top-2 exception, no recovery, cell-1 axis order (z, y, x) for
          QA features and the cell-1 tier rule. Used only by check_regression.py.
  final   exact surface distances, QA features in (x, y, z) order, Methods tier rule. Recovered
          masks (*_FinalRec) are written for secondary analyses; QA uses the unrecovered final mask
          unless --qa-on-recovered. Paper settings: --legacy-top2 --bilateral-rule gt_overlap for
          VS_002 and the 7 bilateral cases (authors' rules), defaults elsewhere.

Usage
  python run_external_pipeline.py --mode legacy --arms A B --run legacy_regression
  python run_external_pipeline.py --mode final  --arms A B --run final \
         --reuse-transforms "<work_dir>/legacy_regression/cases/ArmB_hrT2"
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import blob_gate, cases, features, io, metrics, postprocess, registration, triage  # noqa: E402
from vsseg.config import load_config, torch_device  # noqa: E402

ARMS = {
    "A": dict(name=cases.ARM_A, tag="ArmA_ceT1", img="external.arma_images", gt="external.arma_gt",
              our="predictions.our_arma", kuj="predictions.kuj_arma", t2=False),
    "B": dict(name=cases.ARM_B, tag="ArmB_hrT2", img="external.armb_images", gt="external.armb_gt",
              our="predictions.our_armb", kuj="predictions.kuj_armb", t2=True,
              gt_legacy="external.armb_gt_legacy"),
}
LEGACY_STRATS = ["Raw", "LCC", "IPM", "M1_Tau020", "M1_Top1", "M1_Top2", "Bilat_Target"]
FINAL_STRATS = LEGACY_STRATS + ["Final", "Final_Rec", "Final_RecNoAnchor"]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["legacy", "final"], required=True)
    ap.add_argument("--arms", nargs="+", default=["A", "B"], choices=["A", "B"])
    ap.add_argument("--run", default=None, help="output sub-folder of work_dir (default = mode)")
    ap.add_argument("--cases", nargs="*", default=None, help="subset of case IDs (testing)")
    ap.add_argument("--reuse-transforms", default=None,
                    help="folder with <case>/<case>_T2_to_T1c.tfm to skip registration")
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-assemble", action="store_true", help="skip building CSVs (parallel runs)")
    ap.add_argument("--assemble-only", action="store_true", help="only build CSVs from saved rows")
    # Final-mode decisions (the defaults are the settings used in the paper)
    ap.add_argument("--bilateral-rule", choices=["treated_side", "gt_overlap"], default="treated_side",
                    help="treated_side: clinical laterality (contour side if missing)")
    ap.add_argument("--legacy-top2", action="store_true", help="keep the VS_002 Top-1+Top-2 exception")
    ap.add_argument("--t2-anchor", choices=["as_graded", "none"], default="as_graded",
                    help="hrT2 recovery: second-model anchor as in the expert images, or none")
    ap.add_argument("--gate-norm", choices=["legacy", "train_matched"], default="train_matched")
    ap.add_argument("--qa-on-recovered", action="store_true",
                    help="compute QA features / concordance on the recovered masks (default: unrecovered, the "
                         "primary pipeline since 2026-11-03; recovered masks are still written for secondary analyses)")
    ap.add_argument("--compare-gate-norm", action="store_true",
                    help="also run the other gate normalisation and record whether the final mask changes")
    return ap


def load_laterality(cfg) -> dict:
    """Case_ID -> 'L' / 'R' from the de-identified clinical table (empty if unavailable)."""
    try:
        t = pd.read_csv(cfg.path("private.rx_dose_csv"))
        return {r.Case_ID: r.Laterality for r in t.itertuples() if r.Laterality in ("L", "R")}
    except Exception:
        return {}


def gt_key(arm: dict, cfg, legacy: bool) -> str:
    """Legacy runs read the old per-arm reference copy; final runs use one reference per patient."""
    k = arm.get("gt_legacy")
    return k if (legacy and k and k.split(".")[1] in cfg["external"]) else arm["gt"]


def side_from_laterality(lat, img: sitk.Image):
    """'L'/'R' -> +1/-1 along the image x index (LPS: +x physical = patient left)."""
    if lat not in ("L", "R"):
        return None
    return (1 if lat == "L" else -1) * int(np.sign(img.GetDirection()[0]) or 1)


# ---------------------------------------------------------------------------
def process_case(case_id, arm, cfg, gate_models, device, opts, out_case_dir, laterality):
    legacy = opts.mode == "legacy"
    tfm_dir = opts.reuse_transforms
    max_pts = metrics.LEGACY_MAX_PTS if legacy else None
    is_bilat = cases.is_bilateral(case_id)
    is_002 = cases.is_legacy_top2(case_id)
    rule = "gt_overlap" if legacy else opts.bilateral_rule
    use_top2 = legacy or opts.legacy_top2
    gate_norm = "legacy" if legacy else opts.gate_norm

    mri_path = io.find_case_file(cfg.path(arm["img"]), case_id)
    gt_path = io.find_case_file(cfg.path(gt_key(arm, cfg, legacy)), case_id)
    if mri_path is None or gt_path is None:
        return None
    mri_img = sitk.ReadImage(str(mri_path))
    gt_img = sitk.ReadImage(str(gt_path))
    p_our_img = io.load_probability_map_sitk(cfg.path(arm["our"]), case_id, mri_img)
    p_kuj_img = io.load_probability_map_sitk(cfg.path(arm["kuj"]), case_id, mri_img)

    shift = 0.0
    work_img = mri_img
    if arm["t2"]:
        t1c_img = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), case_id)))
        center = registration.tumor_physical_center(gt_img, sitk.GetArrayViewFromImage(gt_img) > 0)
        saved = Path(tfm_dir) / case_id / f"{case_id}_T2_to_T1c.tfm" if tfm_dir else None
        if saved is not None and saved.exists():
            tfm = sitk.ReadTransform(str(saved))
        else:
            tfm = registration.register_t2_to_t1c(mri_img, t1c_img, center)
        sitk.WriteTransform(tfm, str(out_case_dir / f"{case_id}_T2_to_T1c.tfm"))
        shift = registration.shift_magnitude_mm(tfm, center)
        work_img = io.resample_like(mri_img, t1c_img, tfm)
        p_our_img = io.resample_like(p_our_img, t1c_img, tfm)
        p_kuj_img = io.resample_like(p_kuj_img, t1c_img, tfm)

    gt_img = io.resample_like(gt_img, work_img, interpolator=sitk.sitkNearestNeighbor, default=0)
    sitk.WriteImage(gt_img, str(out_case_dir / f"{case_id}_GT.nii.gz"))

    mri = io.to_xyz(work_img)
    gt = (io.to_xyz(gt_img, np.uint8) > 0).astype(np.uint8)
    spacing = np.array(work_img.GetSpacing(), dtype=np.float32)
    vox_mm3 = float(np.prod(spacing))
    p_maps = {"Our_Model": io.to_xyz(p_our_img), "Kujawa": io.to_xyz(p_kuj_img)}
    if arm["t2"]:
        p_maps["Ensemble_Max"] = np.maximum(p_maps["Our_Model"], p_maps["Kujawa"])
    del p_our_img, p_kuj_img

    gt_surf = metrics.Surface(gt, spacing, max_pts)
    ctx = blob_gate.GateContext(mri, norm=gate_norm)
    ctx_alt = None
    if not legacy and opts.compare_gate_norm:
        ctx_alt = blob_gate.GateContext(mri, norm="legacy" if gate_norm == "train_matched" else "train_matched")
    side_gt = postprocess.treated_side_from_reference(gt, ctx)
    side_clin = side_from_laterality(laterality.get(case_id), work_img)
    side = side_clin if side_clin is not None else side_gt

    bench = {"Arm": arm["name"], "Case_ID": case_id, "Is_Bilateral_7": int(is_bilat),
             "Is_Case_002": int(is_002), "Shift_Mag_mm": shift, "GT_Vol_cc": gt.sum() * vox_mm3 / 1000.0,
             "Laterality_Clinical": laterality.get(case_id), "Side_From_Clinical": side_clin,
             "Side_From_Contour": side_gt, "Side_Used": side, "Gate_Norm": gate_norm}
    blob_rows, final_masks, base_masks = [], {}, {}

    for tag, p in p_maps.items():
        masks, blobs, info = postprocess.select_components(p, gate_models, ctx, vox_mm3, device, gt=gt,
                                                          treated_side=side)
        key = postprocess.final_mask_key(is_bilat, is_002, rule, use_legacy_top2=use_top2)
        masks["Bilat_Target"] = masks["Bilat_Target_GT"] if rule == "gt_overlap" else masks["Bilat_Target_Side"]
        masks["Final"] = masks[key]
        base_masks[tag] = masks["Final"]
        if ctx_alt is not None:
            alt, _, _ = postprocess.select_components(p, gate_models, ctx_alt, vox_mm3, device, gt=gt,
                                                      treated_side=side)
            bench[f"{tag}_AltGateNorm_Final_Differs"] = int(not np.array_equal(alt[key], masks["Final"]))
            bench[f"{tag}_AltGateNorm_Final_Dice"] = metrics.dice_hd95_assd(alt[key], gt, spacing, gt_surf)[0]
            del alt
        for b in blobs:
            blob_rows.append({"Arm": arm["name"], "Model": tag, "Case_ID": case_id,
                              "Is_Bilateral_7": int(is_bilat), "Is_Case_002": int(is_002),
                              "Blob_ID": b["b_id"], "Model1_Rank": b["rank_m1"], "Model1_Prob": b["model1_p"],
                              "Vol_cc": b["vol_cc"], "Voxel_Count": b["voxel_count"],
                              "GT_Overlap_Voxels": b["overlap_vox"], "Is_In_GT": b["is_true_tumor"],
                              "Centroid_x": b["cx"]})
        bench[f"{tag}_Selected_Key"] = key
        bench[f"{tag}_Side_Target_Differs_From_GT_Target"] = int(info.get("gt_target") != info.get("side_target"))
        final_masks[tag] = masks

    # ---- 3D boundary recovery (final mode) ------------------------------------------
    if not legacy:
        for tag in p_maps:
            if arm["t2"] and opts.t2_anchor == "as_graded":  # second anchor, as in the expert images
                sec = {"Our_Model": base_masks["Kujawa"], "Kujawa": base_masks["Our_Model"],
                       "Ensemble_Max": base_masks["Our_Model"] | base_masks["Kujawa"]}[tag]
            else:
                sec = None
            m = final_masks[tag]
            m["Final_Rec"] = postprocess.recover_boundary(p_maps[tag], m["Final"], spacing, sec)
            m["Final_RecNoAnchor"] = (postprocess.recover_boundary(p_maps[tag], m["Final"], spacing, None)
                                      if sec is not None else m["Final_Rec"])

    # ---- metrics for every strategy -----------------------------------------------
    strategies = LEGACY_STRATS if legacy else FINAL_STRATS
    geo = {}
    for tag, m in final_masks.items():
        for s in strategies:
            if legacy:
                d, h, _ = metrics.dice_hd95_assd(m[s], gt, spacing, gt_surf, max_pts)
                bench[f"{tag}_{s}_Dice"], bench[f"{tag}_{s}_HD95"] = d, h
            else:
                fm = metrics.full_metrics(m[s], gt, spacing, gt_surf, None)
                for k, v in fm.items():
                    geo[f"{tag}_{s}_{k}"] = v
                bench[f"{tag}_{s}_Dice"], bench[f"{tag}_{s}_HD95"] = fm["DSC"], fm["HD95_mm"]
        if legacy:
            bench[f"{tag}_Final_Dice"] = bench[f"{tag}_{_legacy_alias(bench[f'{tag}_Selected_Key'])}_Dice"]
            bench[f"{tag}_Final_HD95"] = bench[f"{tag}_{_legacy_alias(bench[f'{tag}_Selected_Key'])}_HD95"]

    # ---- QA report: final masks, concordance, features ------------------------------
    final_key = "Final_Rec" if (not legacy and opts.qa_on_recovered) else "Final"
    qa = {"Arm": arm["name"], "Case_ID": case_id, "Is_Bilateral_7": int(is_bilat), "Is_Case_002": int(is_002),
          "GT_Vol_cc": float(np.sum(gt)) * vox_mm3 / 1000.0}
    if legacy:  # Script.ipynb cell 1 worked on (z, y, x) arrays
        T = lambda a: a.transpose(2, 1, 0)  # noqa: E731
        sp, gt_q, mri_q = spacing[::-1].copy(), T(gt), T(mri)
        get_m = lambda tag: T(final_masks[tag][final_key])  # noqa: E731
        get_p = lambda tag: T(p_maps[tag])  # noqa: E731
        surf_q = metrics.Surface(gt_q, sp, max_pts)
    else:
        sp, gt_q, mri_q, surf_q = spacing, gt, mri, gt_surf
        get_m = lambda tag: final_masks[tag][final_key]  # noqa: E731
        get_p = lambda tag: p_maps[tag]  # noqa: E731
    conc = metrics.inter_model_concordance(get_m("Our_Model"), get_m("Kujawa"), sp, max_pts)
    tier_fn = triage.concordance_tier_legacy_cell1 if legacy else triage.concordance_tier
    conc["DualModel_Triage_Tier"] = tier_fn(conc["DualModel_DSC_inter"], conc["DualModel_HD95_inter_mm"])
    qa.update(conc)
    hmin, hspan = features.head_box(mri_q)
    bstats = features.brain_stats(mri_q)
    for tag in p_maps:
        fm = metrics.full_metrics(get_m(tag), gt_q, sp, surf_q, max_pts)
        qa.update({f"{tag}_{k}": v for k, v in fm.items()})
        feats = features.extract_features(get_m(tag), get_p(tag), mri_q, sp, hmin, hspan,
                                          prefix=f"{tag}_feat_", stats=bstats)
        if legacy and not arm["t2"]:
            # The Sep-2026 Arm A QA file came from an earlier cell-1 version that named the
            # (z, y, x) centroid axes correctly; only Arm B used the swapped names.
            feats[f"{tag}_feat_norm_x"], feats[f"{tag}_feat_norm_z"] = (feats[f"{tag}_feat_norm_z"],
                                                                        feats[f"{tag}_feat_norm_x"])
        qa.update(feats)

    # ---- write masks ----------------------------------------------------------------
    for tag, m in final_masks.items():
        sitk.WriteImage(io.from_xyz(m["Final"], work_img, True), str(out_case_dir / f"{case_id}_{tag}_Final.nii.gz"))
        if not legacy:
            sitk.WriteImage(io.from_xyz(m["Final_Rec"], work_img, True),
                            str(out_case_dir / f"{case_id}_{tag}_FinalRec.nii.gz"))
            if arm["t2"]:
                sitk.WriteImage(io.from_xyz(m["Final_RecNoAnchor"], work_img, True),
                                str(out_case_dir / f"{case_id}_{tag}_FinalRecNoAnchor.nii.gz"))
    return bench, blob_rows, qa, geo


def _legacy_alias(key: str) -> str:
    return "Bilat_Target" if key.startswith("Bilat_Target") else key


# ---------------------------------------------------------------------------
def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    run_dir = cfg.path("outputs.work_dir") / (args.run or args.mode)
    if args.assemble_only:
        assemble(run_dir)
        return
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(int(cfg.runtime.get("sitk_threads", 8)))
    device = torch_device(cfg)
    gate_models = blob_gate.load_ensemble(cfg.path("models.blob_gate_dir"), device)
    laterality = {} if args.mode == "legacy" else load_laterality(cfg)
    (run_dir / "rows").mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_args.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    for a in args.arms:
        arm = ARMS[a]
        gt_files = sorted(cfg.path(gt_key(arm, cfg, args.mode == "legacy")).glob("*.nii.gz"))
        case_ids = [cases.normalize_case_id(p.name) for p in gt_files]
        if args.cases:
            wanted = {cases.normalize_case_id(c) for c in args.cases}
            case_ids = [c for c in case_ids if c in wanted]
        print(f"{arm['name']}: {len(case_ids)} cases -> {run_dir}")
        for cid in tqdm(case_ids, desc=arm["tag"], mininterval=1.0):
            row_file = run_dir / "rows" / f"{arm['tag']}__{cid}.json"
            if row_file.exists():
                continue
            out_case = run_dir / "cases" / arm["tag"] / cid
            out_case.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            try:
                res = process_case(cid, arm, cfg, gate_models, device, args, out_case, laterality)
            except Exception as exc:
                print(f"\n[{cid}] FAILED: {exc!r}")
                continue
            if res is None:
                print(f"\n[{cid}] missing input, skipped")
                continue
            bench, blobs, qa, geo = res
            with open(row_file, "w") as f:
                json.dump({"bench": bench, "blobs": blobs, "qa": qa, "geo": geo, "sec": time.time() - t0},
                          f, default=float)

    if not args.no_assemble:
        assemble(run_dir)


def assemble(run_dir: Path):
    """Collect per-case JSON rows into CSV tables."""
    rows = [json.load(open(p)) for p in sorted((run_dir / "rows").glob("*.json"))]
    if not rows:
        return
    arm_order = {cases.ARM_A: 0, cases.ARM_B: 1}
    bench = pd.DataFrame([r["bench"] for r in rows])
    bench = bench.sort_values(["Arm", "Case_ID"], key=lambda s: s.map(arm_order) if s.name == "Arm" else s)
    bench.to_csv(run_dir / "Master_All_Cases_Benchmark.csv", index=False)
    pd.DataFrame([b for r in rows for b in r["blobs"]]).to_csv(run_dir / "Detailed_Per_Blob_Master.csv", index=False)
    qa = pd.DataFrame([r["qa"] for r in rows])
    qa = qa.sort_values(["Arm", "Case_ID"], key=lambda s: s.map(arm_order) if s.name == "Arm" else s)
    qa.to_csv(run_dir / "Master_Full_Geometric_QA_Report.csv", index=False)
    geo = pd.DataFrame([{"Arm": r["bench"]["Arm"], "Case_ID": r["bench"]["Case_ID"], **r["geo"]} for r in rows])
    if geo.shape[1] > 2:
        geo.to_csv(run_dir / "All_Strategies_Full_Metrics.csv", index=False)
    print(f"Assembled {len(rows)} case rows in {run_dir}")


if __name__ == "__main__":
    main()
