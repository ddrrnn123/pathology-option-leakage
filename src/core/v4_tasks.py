"""Task definitions for the test sets CRC-HGD and Databiox."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import confirm_run
import v3_run

ROOT = confirm_run.ROOT
V4 = ROOT / "data/splits/test_v4"
FX4_PATH = V4 / "fx_sets.json"

DATASETS = {
    "n5": dict(organ="colorectal", classes=["G1", "G2", "G3"],
               names={"G1": "Well-differentiated adenocarcinoma",
                      "G2": "Moderately differentiated adenocarcinoma",
                      "G3": "Poorly differentiated adenocarcinoma"}),
    "n6": dict(organ="breast", classes=["G1", "G2", "G3"],
               names={"G1": "Invasive ductal carcinoma, Nottingham grade 1",
                      "G2": "Invasive ductal carcinoma, Nottingham grade 2",
                      "G3": "Invasive ductal carcinoma, Nottingham grade 3"}),
}
_LEX = ["carcinoma", "cancer", "malignan", "benign", "invasive ductal", "idc", "grade", "g1", "g2", "g3",
        "differentiat", "nottingham", "elston"]
DX_V4 = {"n5": list(_LEX), "n6": list(_LEX)}
TASKS = {"n5": ("n5", V4 / "n5", ["B", "FX-L"]), "n6": ("n6", V4 / "n6", ["B", "FX-L"])}

for k, v in DX_V4.items():
    assert k not in confirm_run.DX or confirm_run.DX[k] == v, k
    confirm_run.DX[k] = v
for k, v in TASKS.items():
    assert k not in v3_run.DATA or v3_run.DATA[k] == v, k
    v3_run.DATA[k] = v

_fx_sets_v3 = v3_run.fx_sets


def fx_sets(task):
    if task in TASKS:
        return {"FX-L": json.loads(FX4_PATH.read_text())[task]["FX-L"]["queries"]}
    return _fx_sets_v3(task)


v3_run.fx_sets = fx_sets
