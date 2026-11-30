import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from the project .env into os.environ (existing variables win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()
CONFIG_DIR = ROOT / "config"
CACHE_DIR = ROOT / "data" / "cache"
OUTPUT_DIR = ROOT / "data" / "output"


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


MAIN = "main"   # key of the single policy portfolio in outputs (Stage E)


def portfolio_label(ref: dict) -> str:
    """'65/35' for {equities: 0.65, govt_bonds: 0.35}."""
    return f"{ref['equities'] * 100:.0f}/{ref['govt_bonds'] * 100:.0f}"


def load_saa_config() -> dict:
    """saa.yaml with `profiles` derived from the investor policy: one portfolio, the reference (Stage E).
    Sensitivity references are run separately (one table), not as profiles."""
    cfg = load_yaml("saa.yaml")
    if "profiles" in cfg:
        raise ValueError("saa.yaml: `profiles` is retired; set investor.reference instead")
    cfg["profiles"] = {MAIN: dict(cfg["investor"]["reference"])}
    return cfg


def load_universe() -> dict:
    return load_yaml("universe.yaml")

