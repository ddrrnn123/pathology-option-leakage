"""Task definitions for N1 and N4: diagnosis lexicons and manifest dirs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_run

ROOT = confirm_run.ROOT
V3 = ROOT / "data/splits/confirm_v3"

DX_V3 = {
    "n1": ["adenoma", "tubular", "tubulovillous", "grade"],
    "n4": ["squamous", "carcinoma", "cancer", "malignan", "neoplas", "grade", "differentiat",
           "scc", "nsclc"],
}

TASKS = {
    "n1": ("n1", V3 / "n1", ["B", "A", "FX-L"]),
    "n4": ("n4", V3 / "n4", ["B", "A", "FX-L"]),
}

for k, v in DX_V3.items():
    assert k not in confirm_run.DX or confirm_run.DX[k] == v, k
    confirm_run.DX[k] = v
