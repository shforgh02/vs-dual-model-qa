"""Load `config/paths.yaml` (or the file named by the VSSEG_CONFIG environment variable)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = CODE_ROOT / "config" / "paths.yaml"


class Config(dict):
    """Nested dict with attribute access. Values under path-like keys are returned as Path."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        return Config(value) if isinstance(value, dict) else value

    def path(self, dotted: str) -> Path:
        """cfg.path("external.arma_images") -> Path"""
        node = self
        for part in dotted.split("."):
            node = node[part]
        return Path(node)

    def paths(self, dotted: str) -> list[Path]:
        node = self
        for part in dotted.split("."):
            node = node[part]
        return [Path(p) for p in node]


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("VSSEG_CONFIG", DEFAULT_CONFIG))
    if not path.exists():
        raise FileNotFoundError(
            f"Config not found: {path}. Copy config/paths.example.yaml to config/paths.yaml and edit it."
        )
    with open(path, encoding="utf-8") as f:
        return Config(yaml.safe_load(f))


def torch_device(cfg: Config):
    import torch

    choice = cfg.get("runtime", {}).get("torch_device", "auto")
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)
