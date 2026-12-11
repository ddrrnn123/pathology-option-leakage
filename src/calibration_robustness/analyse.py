"""Calibration robustness (post hoc): analyse the extended probes."""
import csv, json, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.ROOT / "outputs/calibration_robustness"
SEEDS = [f"noise_s{s}" for s in range(5)]
NEWROWS = [(s, f"Noise seed {s[-1]}") for s in SEEDS] + [("noise_mean", "Noise (mean of 5)"), ("dsmean", "Dataset mean (blurred)")]


def main(run):
    src = json.loads((C.ROOT / "outputs/analysis/probe.json").read_text())
    recs, priors_out, mass, det = {}, {}, {}, {}
    for ds in C.DATASETS:
        meta = C.meta_of(ds)
        classes = meta["classes"]
        P = C.stored_P(ds)
        Q = C.load_P(run / ds / f"probes_{C.PERCEIVER}.jsonl")
        need = [f"BC|__probe_{n}__|{v}|{oi}" for n in SEEDS + ["dsmean", "gray128"] for v in C.VIEWS for oi in range(4)]
        missing = [k for k in need if k not in Q]
        assert not missing, (ds, missing[:3])
        pri = {"stored": C.class_probs(P, "__blank__", classes, C.VIEWS)}
        for n in SEEDS + ["dsmean"]:
            pri[n] = C.class_probs(Q, f"__probe_{n}__", classes, C.VIEWS)
        pri["noise_mean"] = {c: mean(pri[s][c] for s in SEEDS) for c in classes}
        g128 = C.class_probs(Q, "__probe_gray128__", classes, C.VIEWS)
        det[ds] = max(abs(g128[c] - pri["stored"][c]) for c in classes)
        for n in SEEDS + ["dsmean", "gray128"]:
            mass.setdefault(n, []).extend(r["mass"] for k, r in Q.items() if f"__probe_{n}__" in k)
        ids = {r["image_id"] for r in P.values()} - {"__blank__"}
        img_p = {it["id"]: C.class_probs(P, it["id"], classes, C.VIEWS) for it in meta["items"] if it["id"] in ids}
        recs[ds] = [r for n, pb in pri.items() for r in C.ratio_recs(meta, img_p, pb, f"cal_{n}")]
        priors_out[ds] = dict(pri, gray128_rerun=g128)
    arms = ["cal_stored"] + [f"cal_{n}" for n, _ in NEWROWS]
    R, pooled, _ = C.evaluate(recs, arms)
    for ds in C.DATASETS:
        for k in range(3):
            assert abs(R[ds]["diff"]["cal_stored"][k] - src["datasets"][ds]["diff"]["cal_stored"][k]) < 1e-12, ds
    for k in range(3):
        assert abs(pooled["cal_stored"][k] - src["pooled"]["cal_stored"][k]) < 1e-12
    ref0 = pooled["cal_stored"][0]
    verdict = {}
    for n, label in NEWROWS:
        v = pooled[f"cal_{n}"]
        shift = v[0] - ref0
        verdict[n] = dict(label=label, pooled=v, shift=shift, lower_gt_minus005=v[1] > -0.05, abs_shift_le_002=abs(shift) <= 0.02,
                          insensitive=v[1] > -0.05 and abs(shift) <= 0.02)
    S = dict(rule="analysis/calibration_robustness/RULE.md @ 8a7c71a", run=str(run.relative_to(C.ROOT)),
             reference_gray128_pooled=pooled["cal_stored"], verdict=verdict,
             all_insensitive=all(v["insensitive"] for v in verdict.values()),
             datasets={ds: dict(name=C.NAMES[ds], informative=ds in C.INFORMATIVE, **R[ds]) for ds in C.DATASETS},
             pooled=pooled, priors=priors_out,
             checks=dict(gray128_rerun_max_abs_dev_vs_stored=det,
                         median_letter_mass={n: median(v) for n, v in mass.items()},
                         min_letter_mass={n: min(v) for n, v in mass.items()},
                         stored_row_reproduces_probe_json="exact (|d| < 1e-12)"))
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["probe", "set", "informative", "acc_B", "acc_cal", "diff", "lo95", "hi95", "shift_pooled", "insensitive"])
        for a in arms:
            n = a[4:]
            for ds in C.DATASETS:
                d = R[ds]["diff"][a]
                w.writerow([n, ds, ds in C.INFORMATIVE, R[ds]["acc"]["B"], R[ds]["acc"][a], *d, "", ""])
            v = pooled[a]
            w.writerow([n, "pooled_d1_d2_d3_n4", True, "", "", *v, v[0] - ref0, verdict.get(n, {}).get("insensitive", "")])
    write_table(src, R, pooled, ref0)
    print(json.dumps(dict(verdict=verdict, checks=S["checks"],
                          per_set={a: {ds: [round(x, 4) for x in R[ds]["diff"][a]] for ds in C.DATASETS} for a in arms}), indent=1))


def f(x, sign=True):
    d = Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if d == 0:
        return "0.000"
    s = f"{d:+.3f}" if sign else f"{d:.3f}"
    return f"${s.replace('-', '-')}$" if s.startswith("-") else s


def cell(v):
    est, lo, hi = v
    return f"{f(est)}" + ("$^{\\circ}$" if lo <= 0 <= hi else "")


def write_table(src, R, pooled, ref0):
    OLD = [("gray128", "Grey 128 (used)"), ("gray64", "Grey 64"), ("gray192", "Grey 192"), ("black", "Black"),
           ("white", "White"), ("nullimg", "No image")]
    SETS = ["d1", "d2", "d3", "n4"]
    rows = []
    for key, name in OLD:
        D = src["datasets"]
        pv = src["pooled"][f"cal_{key}"]
        rows.append(f"  {name} & " + " & ".join(cell(D[s]["diff"][f"cal_{key}"]) for s in SETS) +
                    f" & {f(pv[0])} [{f(pv[1])}, {f(pv[2])}] & {f(src['per_probe'][key]['shift'])} & {cell(D['n1']['diff'][f'cal_{key}'])}\\\\")
    rows.append("  \\midrule")
    rows.append("  \\multicolumn{8}{@{}l}{\\emph{Post hoc\\,\\P: noise and blurred probes}}\\\\")
    for key, name in NEWROWS:
        a = f"cal_{key}"
        pv = pooled[a]
        rows.append(f"  {name} & " + " & ".join(cell(R[s]["diff"][a]) for s in SETS) +
                    f" & {f(pv[0])} [{f(pv[1])}, {f(pv[2])}] & {f(pv[0] - ref0)} & {cell(R['n1']['diff'][a])}\\\\")
    tex = r"""\begin{table}[htbp]
\floatconts
  {tab:probe}%
  {\caption{Probe sensitivity of the calibration (exploratory; development sets, Patho-R1 only). Accuracy of \armBCcal\ $-$ \armB\ when the class prior is estimated from each content-free probe. Pooled = mean over D1, D2, D3 and N4 with 95\% slide-cluster bootstrap CI (patient clusters for N4); shift = pooled value minus the grey-128 value. $^{\circ}$95\% CI of the per-set difference includes 0. $^\dagger$N1 is uninformative and not pooled. Rule fixed before the probe outputs existed: insensitive if every probe has a pooled lower bound $> -0.05$ and $|\text{shift}| \le 0.02$. \P\,Rows below the rule are post hoc (fixed before their outputs existed): Gaussian noise $\mathcal{N}(128, 30^2)$ per pixel and channel, one row per seed and one with the prior averaged over the 5 seeds; dataset mean = pixel-wise mean of all images of the set, Gaussian-blurred ($\sigma = 8$\,px).}}%
  {\begin{tabular}{@{}lcccccc c@{}}
  \toprule
  Probe & D1 & D2 & D3 & N4 & Pooled [95\% CI] & Shift & N1$^\dagger$\\
  \midrule
""" + "\n".join(rows) + r"""
  \bottomrule
  \end{tabular}}
\end{table}
"""
    (OUT / "table_probe_extended.tex").write_text(tex)


if __name__ == "__main__":
    main(C.ROOT / Path(sys.argv[1]))
