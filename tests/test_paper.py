import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_paper_builds_from_outputs(tmp_path):
    spec = importlib.util.spec_from_file_location("make_saa_paper", ROOT / "scripts" / "make_saa_paper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.PAPER = tmp_path / "paper.md"
    mod.main()
    text = mod.PAPER.read_text(encoding="utf-8")
    for h in ["## 1. Summary", "## 3. Capital market assumptions", "## 4. Portfolio construction",
              "## 5. Risk assessment", "## 6. Risk budget", "## 7. Implementation and governance", "## 8. Assumptions"]:
        assert h in text
    assert not re.search(r"nan", text, flags=re.I)          # no missing values leak into the paper
