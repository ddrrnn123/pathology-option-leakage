"""Re-run a frozen analysis with its 4-decimal rounding disabled (values for the paper)."""
import builtins, contextlib, importlib, io, json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
module, run, name = sys.argv[1:4]
OUT = ROOT / "outputs/analysis" / name

_write = pathlib.Path.write_text
captured = {}
pathlib.Path.write_text = lambda self, s, *a, **k: captured.__setitem__(str(self), s)
noround = lambda x, n=None: x if n == 4 else builtins.round(x, n)
mods = [importlib.import_module(m) for m in ("confirm_analyse", "p2_c2_analyse", module)]
for m in mods:
    m.round = noround
sys.argv = [module + ".py", run]
with contextlib.redirect_stdout(io.StringIO()):
    rc = mods[-1].main()
pathlib.Path.write_text = _write
if rc or len(captured) != 1:
    sys.exit(f"analysis returned {rc}, captured {list(captured)}")
R = json.loads(next(iter(captured.values())))
R["_provenance"] = dict(module=module, run=run, note="4-dp rounding disabled; otherwise the frozen analysis code")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(R, indent=1))
print(f"wrote {OUT}")
