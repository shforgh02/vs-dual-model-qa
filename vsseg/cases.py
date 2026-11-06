"""Case identifiers and cohort flags for the external cohort."""
from __future__ import annotations

ARM_A = "Arm A (ceT1 MRI)"
ARM_B = "Arm B (T2 MRI)"

# Patients with bilateral vestibular schwannoma (clinical record). The radiosurgical
# reference contour covers only the treated side.
BILATERAL_CASES = frozenset({"VS_010", "VS_028", "VS_036", "VS_055", "VS_097", "VS_099", "VS_136"})

# Legacy exception used in the Sep-2026 pipeline only (final mask = Top-1 ∪ Top-2 for this
# case). Kept so the regression check can reproduce the old CSVs; disabled in the final run.
LEGACY_TOP2_CASES = frozenset({"VS_002"})


def normalize_case_id(name: str) -> str:
    """'VS_2', 'vs_002_0000.nii.gz' -> 'VS_002'."""
    s = name.upper().replace(".NII.GZ", "").replace(".NII", "").replace(".NPZ", "")
    s = s.replace("_0000", "")
    parts = s.split("_")
    if len(parts) >= 2 and parts[0] == "VS" and parts[1].isdigit():
        return f"VS_{int(parts[1]):03d}"
    return s


def case_uid(case_id: str) -> int:
    """'VS_024' -> 24 (the institutional case number)."""
    return int(normalize_case_id(case_id).split("_")[1])


def is_bilateral(case_id: str) -> bool:
    return normalize_case_id(case_id) in BILATERAL_CASES


def is_legacy_top2(case_id: str) -> bool:
    return normalize_case_id(case_id) in LEGACY_TOP2_CASES
