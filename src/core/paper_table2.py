"""Table 2 (accuracy) and appendix tables G1 (72B decision model) and G2 (readout)."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/analysis"
OUT = ROOT / "tables"
BC = json.loads((SRC / "p2bc.json").read_text())
RX = json.loads((SRC / "p2rx.json").read_text())
SETS = [("d1", "D1"), ("d2", "D2"), ("d3", "D3"), ("n1", "N1$^\\dagger$"), ("n4", "N4")]
POOL = ["d1", "d2", "d3", "n4"]

for k, _ in SETS:
    for arm in ("B", "FX-L"):
        assert abs(BC["datasets"][k]["acc"][arm] - RX["datasets"][k]["acc_4b"][arm]) < 1e-12, (k, arm)


def r3(x):
    return Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


def num(x):
    d = r3(x)
    return f"${d}$" if d < 0 else f"{d}"


def sgn(x):
    d = r3(x)
    if d == 0:
        return "0.000"
    return f"${d}$" if d < 0 else f"$+{d}$"


def ci(v, signed=True):
    f = sgn if signed else num
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


def acc(k, arm, src="bc"):
    if k == "pooled":
        return mean(acc(d, arm, src) for d in POOL)
    return BC["datasets"][k]["acc"][arm] if src == "bc" else RX["datasets"][k]["acc_72b"][arm]


def diff(k, key, src):
    J = BC if src == "bc" else RX
    return J["pooled_informative"][key] if k == "pooled" else J["datasets"][k]["diff"][key]


def table(label, caption, cols, header, rows):
    t = ["\\begin{table}[htbp]", "\\floatconts", f"  {{{label}}}%", "  {\\caption{" + caption + "}}%",
         f"  {{\\begin{{tabular}}{{@{{}}l{'c' * cols}@{{}}}}", "  \\toprule", "  " + header + "\\\\", "  \\midrule"]
    for k, name in SETS + [("pooled", "Pooled")]:
        if k == "pooled":
            t.append("  \\midrule")
        t.append(f"  {name} & " + " & ".join(rows(k)) + "\\\\")
    return "\n".join(t + ["  \\bottomrule", "  \\end{tabular}}", "\\end{table}"]) + "\n"


NOTE_N1 = ("$^\\dagger$N1 is uninformative (accuracy of \\armB\\ with Patho-R1 below 0.65) and is excluded from the "
           "pooled values.")
CI_NOTE = ("Differences with 95\\% slide-cluster bootstrap CIs (patient clusters for N4); pooled = mean over D1, D2, "
           "D3 and N4; computed before rounding.")

t2 = table(
    "tab:acc",
    "Decision accuracy with Patho-R1 as perceiver and the 4B reasoner (\\armB, FX-L) or no reasoner (BCxT). "
    + CI_NOTE + " " + NOTE_N1,
    5, "Set & B & FX-L & BCxT & FX-L $-$ B [95\\% CI] & BCxT $-$ B [95\\% CI]",
    lambda k: [num(acc(k, "B")), num(acc(k, "FX-L")), num(acc(k, "BCxT")),
               ci(diff(k, "4B:FX-L-B", "rx")), ci(diff(k, "BCxT-B", "bc"))])

g1 = table(
    "tab:reasoner72",
    "Accuracy with Qwen2.5-VL-72B (text-only) as reasoner on the same Patho-R1 evidence as Table~\\ref{tab:acc}. "
    "dGap = (FX-L $-$ B under 72B) $-$ (FX-L $-$ B under 4B). " + CI_NOTE + " " + NOTE_N1,
    4, "Set & B (72B) & FX-L (72B) & FX-L $-$ B (72B) [95\\% CI] & dGap [95\\% CI]",
    lambda k: [num(acc(k, "B", "rx")), num(acc(k, "FX-L", "rx")), ci(diff(k, "72B:FX-L-B", "rx")),
               ci(diff(k, "dGap FX-L", "rx"))])

bxt = BC["pooled_informative"]["BCxT-BC"]
g2 = table(
    "tab:readout",
    "Class-probability readout without a reasoner. BC: perceiver not shown the offered pair; BD: perceiver shown "
    "the pair, same readout. " + CI_NOTE + f" Pooled BCxT $-$ BC (test-time augmentation): {ci(bxt)}. " + NOTE_N1,
    4, "Set & BC & BD & BC $-$ BD [95\\% CI] & BD $-$ B [95\\% CI]",
    lambda k: [num(acc(k, "BC")), num(acc(k, "BD")), ci(diff(k, "BC-BD", "bc")), ci(diff(k, "BD-B", "bc"))])

(OUT / "table2.tex").write_text(t2)
(OUT / "tableG1_reasoner.tex").write_text(g1)
(OUT / "tableG2_readout.tex").write_text(g2)


def md(tex):
    rows = [l.strip().rstrip("\\").strip() for l in tex.splitlines() if "&" in l]
    clean = lambda s: s.replace("$", "").replace("^\\dagger", "†").replace("\\%", "%").replace(" -", " −") \
        .replace("[-", "[−").replace(", -", ", −").replace("{-", "−").replace("-0", "−0")
    out = ["| " + " | ".join(clean(c.strip()) for c in r.split("&")) + " |" for r in rows]
    return "\n".join([out[0], "|" + "---|" * (out[0].count("|") - 1)] + out[1:])


(OUT / "table2.md").write_text("\n\n".join(f"### {n}\n\n{md(t)}" for n, t in
                                           [("Table 2", t2), ("Appendix G1", g1), ("Appendix G2", g2)]) + "\n")
print((OUT / "table2.md").read_text())
