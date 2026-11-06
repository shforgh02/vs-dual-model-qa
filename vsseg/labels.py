"""Display names for figures. Data files and CSV labels keep their original names.

Model A = the nnU-Net trained in this study (TCIA Vestibular-Schwannoma-SEG + UCSD-VS-Longitudinal subset).
Model B = the public nnU-Net of Kujawa et al. (Front Comput Neurosci 2024), used with its released weights.
"""
from __future__ import annotations

_MAP = (("Kujawa et al.", "Model B"), ("Our model", "Model A"), ("Our_Model", "Model A"), ("Kujawa", "Model B"))


def display(label: str) -> str:
    """Return the manuscript name for a data label, e.g. 'ceT1 · Our model' -> 'ceT1 · Model A'."""
    for old, new in _MAP:
        label = label.replace(old, new)
    return label
