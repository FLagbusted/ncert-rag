from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TENANT_SUBDIRS = ("sources", "extracted", "chunks", "index", "figures", "outputs", "logs",
                  "auth")


def load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_settings(path: str | Path | None = None) -> dict:
    return load_yaml(path or REPO_ROOT / "config" / "settings.yaml")


@dataclass(frozen=True)
class Tenant:
    """One school. Every path for that school hangs off `root`; nothing is shared."""

    name: str
    root: Path

    @classmethod
    def from_settings(cls, name: str, settings: dict, base: Path | None = None) -> "Tenant":
        if not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"tenant name must be alphanumeric/-/_: {name!r}")
        data_root = Path(settings.get("data_root", "data/tenants"))
        if not data_root.is_absolute():
            data_root = (base or REPO_ROOT) / data_root
        return cls(name, data_root / name)

    def dir(self, kind: str) -> Path:
        if kind not in TENANT_SUBDIRS:
            raise ValueError(kind)
        return self.root / kind

    def init(self) -> None:
        for sub in TENANT_SUBDIRS:
            (self.root / sub).mkdir(parents=True, exist_ok=True)
