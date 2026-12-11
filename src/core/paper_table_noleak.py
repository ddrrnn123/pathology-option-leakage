"""Table: option-aware agent vs option-blind designs vs calibrated direct classification."""
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "outputs/analysis/noleak.json").read_text())
OUT = ROOT / "tables"
DEV, FXG, TP = R["dev"]["pooled_D1-D4"], R["dev_fxg"]["pooled_D1-D3"], R["test"]["pooled_T1-T2"]
TA = R["test"]["acc"]

ROWS = [("B", r"\armB", "B", "aware"),
        ("A", r"\armA", "A", "blind"), ("A72", r"\armA\ (72B)", "A (72B)", "blind"),
        ("FX-G", r"\armFXG", "FX-G", "blind"),
        ("FX-L", r"\armFXL", "FX-L", "blind"), ("FX-L72", r"\armFXL\ (72B)", "FX-L (72B)", "blind"),
        ("BCxT", r"\armBCxT", "BCxT", "ours"), ("BCxT-cal", r"\armBCcal", "BCxT-cal", "ours")]

EVIDENCE = {
    "B":        ("", "", "", "", "S", "*"),
    "A":        ("S", "P", "P", "P", "S", "P"),
    "A72":      ("", "P", "P", "P", "S", "P"),
    "FX-G":     ("S", None, None, None, "S", None),
    "FX-L":     ("", "", "", "", "S", "P"),
    "FX-L72":   ("", "", "", "", "S", "P"),
    "BCxT":     ("", "", "", "", "S", "P"),
    "BCxT-cal": ("S", "", "", "", None, None),
}


def f(x, signed=False):
    d = Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    s = f"{d:.3f}"
    if s in ("0.000", "-0.000"):
        return "0.000"
    return ("+" + s) if signed and not s.startswith("-") else s


def mark(m, tex=True):
    if not m:
        return ""
    if tex:
        return {"S": r"$^{\S}$", "P": r"$^{\P}$", "*": r"$^{\ast}$"}[m]
    return {"S": "§", "P": "¶", "*": "*"}[m]


def cells(k):
    ev = EVIDENCE[k]
    if k == "FX-G":
        acc = [FXG["acc"]["FX-G"], None, None, None]
        dd = [FXG["diff"]["BCxT-cal-FX-G"], None]
    else:
        acc = [DEV["acc"][k], TA["T1"][k], TA["T2"][k], TP["acc"][k]]
        dd = [None, None] if k == "BCxT-cal" else [DEV["diff"][f"BCxT-cal-{k}"], TP["diff"][f"BCxT-cal-{k}"]]
    return acc, dd, ev


def tex():
    L = [r"\begin{table}[htbp]", r"\floatconts", r"  {tab:noleak}%",
         r"  {\caption{Option-aware \armB\ against option-blind designs and our readouts (Patho-R1 perceiver). "
         r"Accuracy, and the difference \armBCcal\ minus each row with its 95\% cluster bootstrap interval "
         r"(10,000 resamples, second line). Dev = mean of D1--D4; test = mean of T1 and T2. "
         r"Reasoner Qwen3-4B unless marked 72B; all rows are paired on the same images. "
         r"Unmarked: preregistered; $^{\S}$exploratory; $^{\P}$post hoc (test, after unblinding). "
         r"$^{\ast}$Preregistered H1; the 95\% interval is shown here, the primary 97.5\% interval is in "
         r"Table~\ref{tab:test}. $^{\dagger}$T2 is uninformative (\armB\ below 0.65). "
         r"$^{\ddagger}$D1--D3 only (\armFXG\ was not written for D4 and is not run on test); on these three sets "
         r"\armB\ is " + f(FXG["acc"]["B"]) + r". Differences computed before rounding.}}%",
         r"  {\begin{tabular}{@{}lcccccc@{}}", r"  \toprule",
         r"   & \multicolumn{4}{c}{Accuracy} & \multicolumn{2}{c}{\armBCcal\ $-$ row}\\",
         r"  \cmidrule(lr){2-5}\cmidrule(l){6-7}",
         r"  Arm & Dev & T1 & T2$^{\dagger}$ & Test & Dev & Test\\", r"  \midrule"]
    groups = {"aware": r"\emph{Option-aware (reference)}", "blind": r"\emph{Option-blind, existing designs}",
              "ours": r"\emph{Option-blind, ours}"}
    last = None
    for k, lab, _, g in ROWS:
        if g != last:
            if last is not None:
                L.append(r"  \midrule")
            L.append(r"  \multicolumn{7}{@{}l}{" + groups[g] + r"}\\")
            last = g
        acc, dd, ev = cells(k)
        a = [(f(x) + mark(ev[i])) if x is not None else "--" for i, x in enumerate(acc)]
        if k == "FX-G":
            a[0] += r"$^{\ddagger}$"
        d1 = [(f"${f(x[0], True)}$" + mark(ev[4 + i])) if x is not None else "--" for i, x in enumerate(dd)]
        if k == "FX-G":
            d1[0] += r"$^{\ddagger}$"
        L.append(f"  {lab} & " + " & ".join(a + d1) + r"\\")
        if any(x is not None for x in dd):
            ci = [(f"{{[}}${f(x[1], True)}$, ${f(x[2], True)}${{]}}" if x is not None else "") for x in dd]
            L.append("   & & & & & " + " & ".join(ci) + r"\\")
    L += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def md():
    L = ["# Table: option-aware B vs option-blind baselines vs ours", "",
         "Accuracy; BCxT-cal − row with 95% cluster bootstrap CI. Dev = mean D1–D4, Test = mean T1, T2. "
         "Unmarked prereg, § exploratory, ¶ post hoc, * prereg H1 (95% CI shown; primary 97.5% in table_test), "
         "† T2 uninformative, ‡ D1–D3 only (B on D1–D3 = " + f(FXG["acc"]["B"]) + ").", "",
         "| Group | Arm | Dev | T1 | T2† | Test | BCxT-cal − row, dev | BCxT-cal − row, test |",
         "|---|---|---|---|---|---|---|---|"]
    for k, _, lab, g in ROWS:
        acc, dd, ev = cells(k)
        a = [(f(x) + mark(ev[i], False)) if x is not None else "–" for i, x in enumerate(acc)]
        if k == "FX-G":
            a[0] += "‡"
        d = [(f"{f(x[0], True)} [{f(x[1], True)}, {f(x[2], True)}]" + mark(ev[4 + i], False)) if x is not None
             else "–" for i, x in enumerate(dd)]
        if k == "FX-G":
            d[0] += "‡"
        L.append(f"| {g} | {lab} | " + " | ".join(a + d) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    (OUT / "table_noleak.tex").write_text(tex())
    (OUT / "table_noleak.md").write_text(md())
    print(md())
