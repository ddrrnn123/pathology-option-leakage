"""Table 1: option pull of the option-aware agent per dataset and pooled."""
import json, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else \
    ROOT / "outputs/analysis/p3pull.json"
OUT = ROOT / "tables"
SETS = [("d1", "D1"), ("d2", "D2"), ("d3", "D3"), ("n1", "N1$^\\dagger$"), ("n4", "N4")]
PERC = [("patho-r1-7b", "Patho-R1-7B"), ("qwen3-vl-32b", "Qwen3-VL-32B")]

R = json.loads(SRC.read_text())


def f(x):
    d = Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{d:.3f}".replace("-", "−")


def ci(v):
    return f"{f(v[0])} [{f(v[1])}, {f(v[2])}]"


rows = []
for key, name in SETS:
    row = [name]
    for p, _ in PERC:
        c = R["datasets"][key][p]
        row += [f(c["acc"][0]), ci(c["pull"]), f(c["blank_pull"])]
    rows.append(row)
pooled = ["Pooled"]
for p, _ in PERC:
    c = R["pooled"][p]
    pooled += [f(c["acc"][0]), ci(c["pull"]), "—"]
rows.append(pooled)

q = R["pooled"]["qwen3-vl-32b"]
notes = [
    "Arm B (perceiver sees the option pair). Accuracy: Qwen3-4B decision. Pull with 95% slide-cluster bootstrap CI "
    "(patient clusters for N4; 10,000 resamples). Blank: pull on a blank grey image, point estimate.",
    "Pooled: mean over D1, D2, D3, N4. † N1 uninformative (B accuracy < 0.65), not pooled.",
    f"Qwen3-VL-32B − Patho-R1-7B, pooled: accuracy {ci(q['d_acc_vs_ref'])}, pull {ci(q['d_pull_vs_ref'])} "
    "(computed on unrounded values).",
]

OUT.mkdir(parents=True, exist_ok=True)


def tex_num(x):
    s = f(x)
    return f"${s.replace(chr(0x2212), '-')}$" if s.startswith("−") else s


def tex_ci(v):
    return f"{tex_num(v[0])} [{tex_num(v[1])}, {tex_num(v[2])}]"


def tex_signed(x):
    s = f(x).replace("−", "-")
    return f"${s if s.startswith('-') else '+' + s}$"


def tex_signed_ci(v):
    return f"{tex_signed(v[0])} [{tex_signed(v[1])}, {tex_signed(v[2])}]"


body = []
for key, name in SETS:
    a, b = R["datasets"][key]["patho-r1-7b"], R["datasets"][key]["qwen3-vl-32b"]
    body.append(f"  {name} & {tex_num(a['acc'][0])} & {tex_ci(a['pull'])} & {tex_num(a['blank_pull'])} & "
                f"{tex_num(b['acc'][0])} & {tex_ci(b['pull'])}\\\\")
pa, pb = R["pooled"]["patho-r1-7b"], R["pooled"]["qwen3-vl-32b"]
pooled_tex = (f"  Pooled & {tex_num(pa['acc'][0])} & {tex_ci(pa['pull'])} & -- & "
              f"{tex_num(pb['acc'][0])} & {tex_ci(pb['pull'])}\\\\")
caption = ("Accuracy and option pull of arm \\armB\\ per development set, for two perceivers. Blank: pull on a "
           "uniform grey image (point estimate, no CI). $^\\dagger$N1 is uninformative (accuracy of \\armB\\ with "
           "Patho-R1 below 0.65) and is excluded from the pooled values. Pooled Qwen3-VL $-$ Patho-R1: accuracy "
           f"{tex_signed_ci(q['d_acc_vs_ref'])}, pull {tex_signed_ci(q['d_pull_vs_ref'])}; differences computed "
           "before rounding.")
tex = ["\\begin{table}[htbp]", "\\floatconts", "  {tab:pull}%", "  {\\caption{" + caption + "}}%",
       "  {\\begin{tabular}{@{}lccccc@{}}", "  \\toprule",
       "   & \\multicolumn{3}{c}{Patho-R1-7B} & \\multicolumn{2}{c}{Qwen3-VL-32B}\\\\",
       "  \\cmidrule(lr){2-4}\\cmidrule(l){5-6}",
       "  Set & Acc. & Pull [95\\% CI] & Blank & Acc. & Pull [95\\% CI]\\\\", "  \\midrule",
       *body, "  \\midrule", pooled_tex, "  \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
(OUT / "table1.tex").write_text("\n".join(tex) + "\n")

fx = ["\\begin{table}[htbp]", "\\floatconts", "  {tab:qwen-blank}%",
      "  {\\caption{Blank-image pull of arm \\armB\\ with Qwen3-VL-32B as perceiver (uniform grey image; point "
      "estimates, no CI; descriptive).}}%", "  {\\begin{tabular}{@{}l" + "c" * len(SETS) + "@{}}", "  \\toprule",
      "   & " + " & ".join(n for _, n in SETS) + "\\\\", "  \\midrule",
      "  Blank pull & " + " & ".join(tex_num(R["datasets"][k]["qwen3-vl-32b"]["blank_pull"]) for k, _ in SETS)
      + "\\\\", "  \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
(OUT / "tableF_qwen_blank.tex").write_text("\n".join(fx) + "\n")

md = ["| Set | Patho-R1 acc | Patho-R1 pull [95% CI] | Patho-R1 blank | Qwen3-VL acc | Qwen3-VL pull [95% CI] |",
      "|---|---|---|---|---|---|"]
md += ["| " + " | ".join(r[:6]).replace("$^\\dagger$", "†") + " |" for r in rows]
md += ["", f"- {notes[1]}", f"- {notes[2]}", "",
       "Appendix F (descriptive): Qwen3-VL-32B blank pull " +
       ", ".join(f"{n.replace('$^\\dagger$', '')} {f(R['datasets'][k]['qwen3-vl-32b']['blank_pull'])}"
                 for k, n in SETS)]
(OUT / "table1.md").write_text("\n".join(md) + "\n")
print((OUT / "table1.tex").read_text()); print((OUT / "tableF_qwen_blank.tex").read_text())
print(f"source: {SRC}")
