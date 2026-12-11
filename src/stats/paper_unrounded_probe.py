"""paper_unrounded.py for explore_probe_analyse, whose main takes the run dir."""
import builtins, contextlib, importlib, io, json, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
RUN = "outputs/runs/explore_probe_20261118T021403Z"
OUT = ROOT / "outputs/analysis/probe.json"
_write = pathlib.Path.write_text
captured = {}
pathlib.Path.write_text = lambda self, s, *a, **k: captured.__setitem__(str(self), s)
noround = lambda x, n=None: x if n == 4 else builtins.round(x, n)
mods = [importlib.import_module(m) for m in ("confirm_analyse", "p2_c2_analyse", "explore_bc_fusion", "explore_probe_analyse")]
for m in mods:
    m.round = noround
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    mods[-1].main(pathlib.Path(RUN))
pathlib.Path.write_text = _write
assert len(captured) == 1, list(captured)
R = json.loads(next(iter(captured.values())))
R["_provenance"] = dict(module="explore_probe_analyse", run=RUN, note="4-dp rounding disabled; otherwise the frozen analysis code")
OUT.write_text(json.dumps(R, indent=1))
print("wrote", OUT, "insensitive =", R["insensitive"])
