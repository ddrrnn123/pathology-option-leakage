"""Appendix I: probe sensitivity of BCxT-cal (exploratory, dev only)."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "outputs/analysis/probe.json").read_text())
PROBES = [("gray128", "Grey 128 (used)"), ("gray64", "Grey 64"), ("gray192", "Grey 192"), ("black", "Black"),
          ("white", "White"), ("nullimg", "No image")]
SETS = ["d1", "d2", "d3", "n4"]


def f(x, sign=True):
    d = Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if d == 0:
        return "0.000"
    s = f"{d:+.3f}" if sign else f"{d:.3f}"
    return f"${s.replace('-', '-')}$" if s.startswith("-") else s


def cell(v):
    est, lo, hi = v
    mark = "$^{\\circ}$" if lo <= 0 <= hi else ""
    return f"{f(est)}{mark}"


rows = []
for key, name in PROBES:
    D = R["datasets"]
    per = [cell(D[s]["diff"][f"cal_{key}"]) for s in SETS]
    pooled = R["pooled"][f"cal_{key}"]
    shift = R["per_probe"][key]["shift"]
    n1 = cell(D["n1"]["diff"][f"cal_{key}"])
    rows.append(f"  {name} & " + " & ".join(per) +
                f" & {f(pooled[0])} [{f(pooled[1])}, {f(pooled[2])}] & {f(shift)} & {n1}\\\\")

tex = r"""\begin{table}[htbp]
\floatconts
  {tab:probe}%
  {\caption{Probe sensitivity of the calibration (exploratory; development sets, Patho-R1 only). Accuracy of \armBCcal\ $-$ \armB\ when the class prior is estimated from each content-free probe. Pooled = mean over D1, D2, D3 and N4 with 95\% slide-cluster bootstrap CI (patient clusters for N4); shift = pooled value minus the grey-128 value. $^{\circ}$95\% CI of the per-set difference includes 0. $^\dagger$N1 is uninformative and not pooled. Rule fixed before the probe outputs existed: insensitive if every probe has a pooled lower bound $> -0.05$ and $|\text{shift}| \le 0.02$.}}%
  {\begin{tabular}{@{}lcccccc c@{}}
  \toprule
  Probe & D1 & D2 & D3 & N4 & Pooled [95\% CI] & Shift & N1$^\dagger$\\
  \midrule
""" + "\n".join(rows) + r"""
  \bottomrule
  \end{tabular}}
\end{table}
"""
out = ROOT / "tables/tableI_probe.tex"
out.write_text(tex)
print(tex)
