"""Figure — representative cases: four scenarios, two cases each.

Candidates come from fixed rules (up to 10 per scenario, `--candidates` draws review sheets); the authors then chose
two per scenario for image clarity (CHOSEN below).
  A  ceT1, Green tier, both models grade 1 (rule: 1-4 cm3 first, by the lower DSC of the two models)
  B  hrT2, Green tier, Ensemble Max grade <= 2, 1-4 cm3 (by Ensemble Max DSC)
  C  hrT2, Ensemble Max grade >= 3 outside the Red tier, both models under-segment (Green grade 3 first)
  D  hrT2, Red tier, Ensemble Max grade 4 (missed tumours first, by volume)
Axial slice, 70 mm field of view, radiological orientation. Slice rule (fixed, so the slice shows the graded finding):
  A, B  slice with the largest reference area
  C, D  slice with the largest reference area missed by both models (= largest reference area for a missed tumour)
Each panel reports whole-tumour DSC and the DSC on the shown slice (no AI contour on the slice -> DSC 0).
Contours: reference (white), Model A = our model (#eb6834), Model B = Kujawa et al. (#2a78d6).
Chosen IDs, slice index and per-slice DSC -> CSV.

Usage: python fig_examples.py --results <02_Results> --run-dir <work>/final --out-dir <03_Manuscript/Figures>
       [--candidates <dir>]   (review sheets of all candidates instead of the figure)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vsseg import io  # noqa: E402
from vsseg.config import load_config  # noqa: E402

OURS, KUJ, REF = "#eb6834", "#2a78d6", "#ffffff"
INK, INK2 = "#0b0b0b", "#52514e"
FOV_MM = 70.0
T1, T2 = "Arm A (ceT1 MRI)", "Arm B (T2 MRI)"
SCENARIOS = {"A": ("ceT1 · Green tier", "accepted as is"), "B": ("hrT2 · Green tier", "acceptable"),
             "C": ("hrT2 · shared under-segmentation", "major edits"), "D": ("hrT2 · Red tier", "rejected")}
CHOSEN = {"A": ["VS_010", "VS_117"], "B": ["VS_042", "VS_101"], "C": ["VS_052", "VS_138"],
          "D": ["VS_043", "VS_109"]}  # authors' choice from the candidate sheets (2026-11-06)


def tables(R: Path):
    g = pd.read_csv(R / "expert_review/Expert_Grading_Long.csv")
    q = pd.read_csv(R / "external_geometric/Master_Full_Geometric_QA_Report.csv")
    fm = pd.read_csv(R / "extra/Failure_Modes_PerContour.csv")
    return g, q, fm[fm.Label.str.startswith("hrT2 · Ensemble")].set_index("Case_ID")


def candidates(R: Path, n: int = 10) -> dict[str, list[tuple[str, str, bool]]]:
    """(Case_ID, arm, meets the strict rule) per scenario, in rule order."""
    g, q, e = tables(R)
    w = g.pivot_table(index=["Case_ID", "Arm"], columns="Model", values=["Grade", "DSC"]).reset_index()
    w.columns = ["_".join([c for c in col if c]) for col in w.columns]
    w = w.merge(q[["Arm", "Case_ID", "GT_Vol_cc", "DualModel_Triage_Tier"]], on=["Arm", "Case_ID"])
    green, mid = w.DualModel_Triage_Tier == "Tier 1: Green", w.GT_Vol_cc.between(1, 4)
    a = w[w.Arm.eq(T1) & green & (w.Grade_Kujawa == 1) & (w.Grade_Our_Model == 1)]
    a = a.assign(m=a[["DSC_Kujawa", "DSC_Our_Model"]].min(axis=1), rule=mid[a.index])
    b = w[w.Arm.eq(T2) & green & (w.Grade_Ensemble_Max <= 2) & mid].assign(rule=True)
    e = e.reset_index()
    c = e[(e.Gate_Tier != "Tier 3: Red") & (e.Grade >= 3) & (e.Shared_error_if_not_Red == "both under-segment")]
    c = c.assign(rule=(c.Gate_Tier == "Tier 1: Green") & (c.Grade == 3),
                 k=(c.Gate_Tier != "Tier 1: Green") * 2 + (c.Grade == 4))
    d = e[(e.Gate_Tier == "Tier 3: Red") & (e.Grade == 4)]
    d = d.assign(rule=d.Failure_mode == "Miss / wrong structure")
    return {"A": [(r.Case_ID, T1, r.rule) for r in a.sort_values(["rule", "m"], ascending=False).head(n).itertuples()],
            "B": [(r.Case_ID, T2, r.rule) for r in b.sort_values("DSC_Ensemble_Max", ascending=False).head(n).itertuples()],
            "C": [(r.Case_ID, T2, r.rule) for r in c.sort_values(["k", "DSC"]).head(n).itertuples()],
            "D": [(r.Case_ID, T2, r.rule) for r in d.sort_values(["rule", "Vol_ref_cc"], ascending=False).head(n).itertuples()]}


def case_info(R: Path, key: str, cid: str, arm: str) -> dict:
    g, q, e = tables(R)
    qq = q[(q.Case_ID == cid) & (q.Arm == arm)].iloc[0]
    gg = g[(g.Case_ID == cid) & (g.Arm == arm)].set_index("Model").Grade
    return {"Scenario": key, "Case_ID": cid, "Arm": arm, "Tier": qq.DualModel_Triage_Tier,
            "DSC_ours": qq.Our_Model_DSC, "DSC_kujawa": qq.Kujawa_DSC, "DSC_inter": qq.DualModel_DSC_inter,
            "HD95_inter": qq.DualModel_HD95_inter_mm, "Ref_vol_cc": qq.GT_Vol_cc,
            "Failure_mode": e.Failure_mode.get(cid, "") if arm == T2 else "",
            "Grades": "; ".join(f"{m}: {int(v)}" for m, v in gg.items())}


def lps(img):
    return sitk.DICOMOrient(img, "LPS")


def load_case(cfg, run_dir: Path, arm: str, cid: str):
    tag = "ArmA_ceT1" if "ceT1" in arm else "ArmB_hrT2"
    cdir = run_dir / "cases" / tag / cid
    gt = sitk.ReadImage(str(cdir / f"{cid}_GT.nii.gz"))
    t1c = sitk.ReadImage(str(io.find_case_file(cfg.path("external.arma_images"), cid)))
    if tag == "ArmA_ceT1":
        mri = t1c
    else:
        t2 = sitk.ReadImage(str(io.find_case_file(cfg.path("external.armb_images"), cid)))
        tfm = sitk.ReadTransform(str(cdir / f"{cid}_T2_to_T1c.tfm"))
        mri = io.resample_like(t2, t1c, tfm)
    mri = io.resample_like(mri, gt)
    masks = {"ref": gt, "ours": sitk.ReadImage(str(cdir / f"{cid}_Our_Model_Final.nii.gz")),
             "kuj": sitk.ReadImage(str(cdir / f"{cid}_Kujawa_Final.nii.gz"))}
    mri = lps(mri)
    arr = {k: sitk.GetArrayFromImage(lps(v)) > 0 for k, v in masks.items()}
    return sitk.GetArrayFromImage(mri).astype(np.float32), arr, np.array(mri.GetSpacing())


def dsc(a, b) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def pick_slice(m, key: str) -> int:
    """Fixed rule: largest reference area (A, B); largest reference area missed by both models (C, D)."""
    target = m["ref"] & ~m["ours"] & ~m["kuj"] if key in ("C", "D") else m["ref"]
    return int(np.argmax(target.sum(axis=(1, 2))))


def crop(a, cy, cx, hy, hx, fill):
    """Square window centred on (cy, cx); padded if it runs past the image edge."""
    a = np.pad(a, ((hy, hy), (hx, hx)), constant_values=fill)
    return a[cy:cy + 2 * hy, cx:cx + 2 * hx]


def draw(ax, img, m, sp, z, fs=5.6):
    """MRI window and contours on slice z; returns nothing (scale bar included)."""
    ys, xs = np.nonzero(m["ref"][z])
    cy, cx = int(ys.mean()), int(xs.mean())
    hy, hx = int(FOV_MM / 2 / sp[1]), int(FOV_MM / 2 / sp[0])
    im = crop(img[z], cy, cx, hy, hx, float(img[z].min()))
    lo, hi = np.percentile(im, [1, 99.5])
    w, h = im.shape[1] * sp[0], im.shape[0] * sp[1]
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear", extent=(0, w, h, 0))
    for key, col, lw, ls in (("ref", REF, 1.3, "-"), ("kuj", KUJ, 1.1, "-"), ("ours", OURS, 1.1, "--")):
        mk = crop(m[key][z], cy, cx, hy, hx, False).astype(float)
        if mk.any():
            ax.contour(np.linspace(0, w, im.shape[1]), np.linspace(0, h, im.shape[0]), mk, levels=[0.5],
                       colors=[col], linewidths=lw, linestyles=ls)
    side = min(w, h)  # identical square view in every panel, so the columns line up
    ax.set_xlim(0, side)
    ax.set_ylim(side, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.plot([3, 13], [side - 4] * 2, color="#ffffff", lw=1.6)  # 10 mm scale bar
    ax.text(8, side - 5.5, "10 mm", color="#ffffff", fontsize=fs - 0.6, ha="center", va="bottom",
            bbox={"facecolor": "#000000", "alpha": 0.55, "pad": 1.0, "edgecolor": "none"})


def slice_stats(info: dict, m, sp, z: int) -> None:
    ref = m["ref"]
    info.update({"Slice_index": z, "Slice_ref_area_mm2": float(ref[z].sum() * sp[0] * sp[1]),
                 "Slice_DSC_ours": dsc(ref[z], m["ours"][z]), "Slice_DSC_kujawa": dsc(ref[z], m["kuj"][z]),
                 "Slice_recall_ours": float((ref[z] & m["ours"][z]).sum() / ref[z].sum()),
                 "Slice_recall_kujawa": float((ref[z] & m["kuj"][z]).sum() / ref[z].sum()),
                 "Slice_no_AI": not (m["ours"][z].any() or m["kuj"][z].any())})


def caption(info: dict) -> str:
    p = {k: f"{100 * info[k]:.0f}%" for k in ("DSC_ours", "DSC_kujawa", "Slice_DSC_ours", "Slice_DSC_kujawa",
                                              "DSC_inter")}
    none = " (no AI contour)" if info["Slice_no_AI"] else ""
    return (f"DSC, whole tumour: A {p['DSC_ours']}, B {p['DSC_kujawa']}\n"
            f"DSC, shown slice: A {p['Slice_DSC_ours']}, B {p['Slice_DSC_kujawa']}{none}\n"
            f"Between models: DSC {p['DSC_inter']}, HD95 {info['HD95_inter']:.1f} mm")


def short_label(info: dict) -> str:
    tier = info["Tier"].split(": ")[1] + " tier"
    mode = {"Miss / wrong structure": "missed", "Under-segmentation": "under-segmented",
            "Under + over": "under- and over-segmented"}.get(info["Failure_mode"], "")
    return (f"{mode} · " if info["Scenario"] == "D" and mode else f"{tier} · ") + f"{info['Ref_vol_cc']:.1f} cm³"


def legend(fig, y):
    handles = [Line2D([], [], color="#9a9a9a", lw=1.4, label="Reference (clinical contour, shown in white)"),
               Line2D([], [], color=KUJ, lw=1.2, label="Model B"),
               Line2D([], [], color=OURS, lw=1.2, ls="--", label="Model A")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, y))


def figure(cfg, R: Path, run_dir: Path, out: Path) -> list[dict]:
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.7), dpi=300)
    rows = []
    for j, (key, ids) in enumerate(CHOSEN.items()):
        for i, cid in enumerate(ids):
            ax = axes[i, j]
            info = case_info(R, key, cid, T1 if key == "A" else T2)
            img, m, sp = load_case(cfg, run_dir, info["Arm"], cid)
            z = pick_slice(m, key)
            slice_stats(info, m, sp, z)
            draw(ax, img, m, sp, z)
            ax.set_title(f"{key}{i + 1}   {short_label(info)}", loc="left", fontsize=6.4, color=INK, pad=2.5)
            ax.text(0.0, -0.025, caption(info), transform=ax.transAxes, fontsize=5.0, color=INK2, va="top",
                    linespacing=1.4)
            rows.append({"Panel": f"{key}{i + 1}", **info})
    for j, key in enumerate(CHOSEN):
        top, sub = SCENARIOS[key]
        axes[0, j].text(0.0, 1.13, f"{key}   {top}\n      {sub}", transform=axes[0, j].transAxes, fontsize=6.6,
                        fontweight="bold", color=INK, va="bottom", linespacing=1.3)
    fig.tight_layout(rect=(0, 0.035, 1, 1), h_pad=0.8, w_pad=0.4)
    legend(fig, -0.005)
    for ext in ("png", "pdf", "tiff"):
        fig.savefig(out / f"Figure_Case_Examples.{ext}", dpi=500 if ext == "tiff" else 300, bbox_inches="tight",
                    facecolor="#ffffff",
                    **({"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}))
    plt.close(fig)
    return rows


def candidate_sheets(cfg, R: Path, run_dir: Path, out: Path) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, lst in candidates(R).items():
        nc, nr = 5, -(-len(lst) // 5)
        fig, axes = plt.subplots(nr, nc, figsize=(3.6 * nc, 4.9 * nr), dpi=150)
        for k, (ax, (cid, arm, rule)) in enumerate(zip(axes.ravel(), lst), 1):
            info = case_info(R, key, cid, arm)
            img, m, sp = load_case(cfg, run_dir, arm, cid)
            z = pick_slice(m, key)
            slice_stats(info, m, sp, z)
            draw(ax, img, m, sp, z, fs=7.5)
            chosen = cid in CHOSEN[key]
            ax.set_title(f"{key}{k}  {cid}  {'rule' if rule else 'extra'}{'  (chosen)' if chosen else ''}\n"
                         f"{info['Tier'][8:]} · {info['Grades']} · {info['Ref_vol_cc']:.1f} cm³"
                         + (f"\n{info['Failure_mode']}" if info["Failure_mode"] else ""), loc="left", fontsize=8.5,
                         fontweight="bold", color="#b00000" if chosen else INK)
            ax.text(0.0, -0.03, caption(info), transform=ax.transAxes, fontsize=7.5, color=INK2, va="top",
                    linespacing=1.4)
            rows.append({"Candidate": f"{key}{k}", "Meets_rule": rule, "Chosen": chosen, **info})
        for ax in axes.ravel()[len(lst):]:
            ax.axis("off")
        fig.tight_layout(h_pad=5)
        fig.savefig(out / f"Panel_{key}_candidates.png", dpi=150, facecolor="#ffffff", bbox_inches="tight",
                    pad_inches=0.2)
        plt.close(fig)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--candidates", default=None, help="write candidate review sheets to this folder instead")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    R, run_dir = Path(args.results), Path(args.run_dir)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"]})
    if args.candidates:
        rows = candidate_sheets(cfg, R, run_dir, Path(args.candidates))
        pd.DataFrame(rows).round(3).to_csv(Path(args.candidates) / "Candidates.csv", index=False)
        return
    rows = figure(cfg, R, run_dir, Path(args.out_dir))
    df = pd.DataFrame(rows)
    df.to_csv(R / "extra/Figure_Case_Examples_Selection.csv", index=False)
    cols = ["Panel", "Case_ID", "Tier", "Grades", "Ref_vol_cc", "Slice_index", "Slice_DSC_ours", "Slice_DSC_kujawa"]
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
