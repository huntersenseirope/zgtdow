# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Project paths and the settings file."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "reports" / "tables"


def load_config(path=ROOT / "config.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
