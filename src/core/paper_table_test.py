"""Table (Section 4.4): held-out test accuracy and differences to the agent."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "outputs/analysis/p4test.json"
OUT = ROOT / "tables"
R = json.loads(SRC.read_text())
D, P = R["datasets"], R["pooled"]


def f(x, signed=False):
    d = Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    s = f"{d:.3f}"
    if s in ("0.000", "-0.000"):
        return "-0.000" if (signed and x < 0) else "0.000"
    if signed and not s.startswith("-"):
        s = "+" + s
    return s


def m(s):
    return f"${s}$" if s[0] in "+-" else s


ROWS = [
    ("BCxT-cal", "\\armBCcal\\ (H1)", "BCxT-cal (H1)", "BCxT-cal-B (primary interval)"),
    ("MEAN", "\\armMtwo\\ (H2)", "M2 (H2)", "MEAN-B (primary interval)"),
    None,
    ("BCxT", "\\armBCxT", "BCxT", "BCxT-B"),
    ("FX-L", "\\armFXL", "FX-L", "FX-L-B"),
    ("FX-L72", "\\armFXL\\ (72B)", "FX-L (72B)", "FX-L72-B"),
    ("B_direct", "\\armB-direct$^{\\ddagger}$", "B-direct‡", "B_direct-B"),
]
PRIMARY = {"BCxT-cal", "MEAN"}


def est_ci(v):
    return f(v[0], True), f"[{f(v[1], True)}, {f(v[2], True)}]"


tex_body, md_body = [], []
b5, b6 = f(D["n5"]["acc"]["B"]), f(D["n6"]["acc"]["B"])
tex_body.append(f"  \\armB & {b5} & -- & {b6} & -- & --\\\\")
md_body.append(f"| B | {b5} | — | {b6} | — | — |")
for r in ROWS:
    if r is None:
        tex_body.append("  \\midrule")
        tex_body.append("  \\multicolumn{6}{@{}l}{\\emph{Ablations (reported, not tested)}}\\\\")
        md_body.append("| *Ablations (reported, not tested)* | | | | | |")
        continue
    a, lab, mdlab, pk = r
    e5, c5 = est_ci(D["n5"]["diff_vs_B"][a])
    e6, c6 = est_ci(D["n6"]["diff_vs_B"][a])
    ep, cp = est_ci(P[pk])
    star = "$^{\\ast}$" if a in PRIMARY else ""
    tex_body.append(f"  {lab} & {f(D['n5']['acc'][a])} & {m(e5)} & {f(D['n6']['acc'][a])} & {m(e6)} & {m(ep)}{star}\\\\")
    tex_body.append(f"   & & {c5} & & {c6} & {cp}\\\\".replace("[", "{[}").replace("]", "{]}"))
    md_body.append(f"| {mdlab} | {f(D['n5']['acc'][a])} | {e5} {c5} | {f(D['n6']['acc'][a])} | {e6} {c6} | "
                   f"{ep} {cp}{' *' if a in PRIMARY else ''} |")
tex_body = [ln.replace("{[}+", "{[}$+").replace("{[}-", "{[}$-").replace(", +", "$, $+").replace(", -", "$, $-")
            .replace("{]}", "${]}") if "{[}" in ln else ln for ln in tex_body]

caption = ("Held-out test (N5, N6): accuracy and difference to \\armB\\ (Patho-R1 perceiver). Second line of each "
           "row: 95\\% specimen-cluster bootstrap interval (10,000 resamples); $^{\\ast}$pooled H1 and H2 use the "
           "preregistered Bonferroni-corrected 97.5\\% interval. Pooled = mean of N5 and N6. $^{\\dagger}$N6 is "
           "uninformative (\\armB\\ below 0.65); it stays in the pooled estimate as preregistered. "
           "$^{\\ddagger}$Scored per option order (Section~\\ref{sec:arms}), so not strictly comparable to the other "
           "rows. Differences computed before rounding.")
tex = ["\\begin{table}[htbp]", "\\floatconts", "  {tab:test}%", "  {\\caption{" + caption + "}}%",
       "  {\\begin{tabular}{@{}lccccc@{}}", "  \\toprule",
       "   & \\multicolumn{2}{c}{N5} & \\multicolumn{2}{c}{N6$^{\\dagger}$} & Pooled\\\\",
       "  \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-6}",
       "  Arm & Acc. & $-$\\,\\armB & Acc. & $-$\\,\\armB & $-$\\,\\armB\\\\", "  \\midrule",
       *tex_body, "  \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
(OUT / "table_test.tex").write_text("\n".join(tex) + "\n")
md = ["| Arm | N5 acc | N5 − B [95%] | N6† acc | N6 − B [95%] | Pooled − B |", "|---|---|---|---|---|---|", *md_body,
      "", "* pooled H1/H2: 97.5% (Bonferroni); other cells 95%. † N6 uninformative. ‡ B-direct scored per order."]
(OUT / "table_test.md").write_text("\n".join(md) + "\n")
print((OUT / "table_test.tex").read_text())
print((OUT / "table_test.md").read_text())
