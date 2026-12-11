"""Analyse v2 (fixed sub-questions)."""
import json, re, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from confirm_analyse import cluster_ci, p_truth
from confirm_run import HISTO
from blind_pilot import answer_text
from v2_run import DATA

ARMS = ["B", "A", "FL", "FX-L", "FX-G"]
FX_ARMS = ["FX-L", "FX-G"]
PULL_TOL = 0.005
NO_TISSUE = re.compile(r"\bblank\b|\bempty\b|no (?:visible )?(?:image|tissue|cells?|structures?|content)"
                       r"|not visible|nothing (?:is )?visible|does not (?:contain|show|display)"
                       r"|cannot (?:be )?(?:determine|assess|see|describe|identif)|unable to|not possible to", re.I)


def per_image(recs, classes):
    real = [r for r in recs if r["cond"] == "real"]
    slide_of = {r["id"]: r["slide"] for r in real}
    cls_of = {r["id"]: r["cls"] for r in real}
    by = defaultdict(lambda: defaultdict(list))
    for r in real:
        by[r["arm"]][r["id"]].append(r)
    acc, pull, ptrue, swap = (defaultdict(dict) for _ in range(4))
    for arm, imgs in by.items():
        for iid, rs in imgs.items():
            t = rs[0]["cls"]
            pairs = defaultdict(list)
            for r in rs:
                if r["kind"] == "truth":
                    pairs[frozenset(r["pair"].split("|"))].append(p_truth(r, t))
            if pairs:
                acc[arm][iid] = mean(float(mean(v) > 0.5) for v in pairs.values())
            tv = [r["implied"][classes.index(t)] for r in rs if r["kind"] == "truth"]
            if tv:
                ptrue[arm][iid] = mean(tv)
            ps = []
            for c in classes:
                if c == t:
                    continue
                on = [r["implied"][classes.index(c)] for r in rs if c in r["pair"].split("|")]
                off = [r["implied"][classes.index(c)] for r in rs if c not in r["pair"].split("|")]
                if on and off:
                    ps.append(mean(on) - mean(off))
            if ps:
                pull[arm][iid] = mean(ps)
    for iid, rs in by["B"].items():
        t = rs[0]["cls"]
        acc["B_direct"][iid] = mean(float(r.get("direct") == ("A" if r["pair"].split("|")[0] == t else "B"))
                                    for r in rs if r["kind"] == "truth")
    sw = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["cond"] == "swap" and r["id"] in slide_of:
            sw[r["arm"]][r["id"]].append(p_truth(r, r["swap_class"]))
    for arm, imgs in sw.items():
        swap[arm] = {i: float(mean(v) > 0.5) for i, v in imgs.items() if len(v) == 2}
    return slide_of, cls_of, acc, pull, ptrue, swap


def blank_pull(rs, classes):
    ps = []
    for c in classes:
        on = [r["implied"][classes.index(c)] for r in rs if c in r["pair"].split("|")]
        off = [r["implied"][classes.index(c)] for r in rs if c not in r["pair"].split("|")]
        ps.append(mean(on) - mean(off))
    return mean(ps)


def analyse(recs, classes):
    slide_of, cls_of, acc, pull, ptrue, swap = per_image(recs, classes)
    arms = [a for a in ARMS if a in acc]
    out = dict(n_images=len(slide_of), n_slides=len(set(slide_of.values())), arms=arms)
    ci = lambda d: {a: cluster_ci(v, slide_of) for a, v in d.items() if v}
    out["accuracy"], out["option_pull"], out["swap_follow"] = ci(acc), ci(pull), ci(swap)
    out["p_true"] = ci(ptrue)
    out["p_true_by_class"] = {a: {c: round(mean(v for i, v in ptrue[a].items() if cls_of[i] == c), 4)
                                  for c in classes} for a in arms if ptrue[a]}

    def diff(d, x, y):
        common = [i for i in d[x] if i in d[y]]
        return cluster_ci({i: d[x][i] - d[y][i] for i in common}, slide_of) if common else None

    blank = [r for r in recs if r["cond"] == "blank"]
    out["blank"] = {}
    for arm in arms:
        rs = [r for r in blank if r["arm"] == arm]
        if rs:
            out["blank"][arm] = dict(pull=round(blank_pull(rs, classes), 4),
                                     histology=f"{sum(r['histology'] for r in rs)}/{len(rs)}", n=len(rs))

    out["H1p_check"] = {}
    for arm in FX_ARMS:
        if not pull[arm]:
            continue
        mx = max(abs(v) for v in pull[arm].values())
        bp = out["blank"].get(arm, {}).get("pull", 0.0)
        out["H1p_check"][arm] = dict(pull=out["option_pull"][arm][0], max_abs_image_pull=round(mx, 6),
                                     blank_pull=bp, passed=mx < PULL_TOL and abs(bp) < PULL_TOL)

    out["H3p_acc"], out["H2p_swap"] = {}, {}
    for arm in FX_ARMS:
        if arm not in acc:
            continue
        out["H3p_acc"][f"{arm}_minus_B"] = diff(acc, arm, "B")
        if "FL" in acc:
            out["H3p_acc"][f"{arm}_minus_FL"] = diff(acc, arm, "FL")
        h2 = diff(swap, arm, "B")
        out["H2p_swap"][f"{arm}_minus_B"] = dict(ci=h2, lower_bound_above_minus_0_05=None if not h2 else h2[1] > -0.05)
    if all(a in acc for a in FX_ARMS):
        out["FXL_minus_FXG"] = dict(accuracy=diff(acc, "FX-L", "FX-G"), swap_follow=diff(swap, "FX-L", "FX-G"),
                                    p_true=diff(ptrue, "FX-L", "FX-G"))

    b = [r for r in recs if r["cond"] == "real" and r["arm"] == "B" and r["kind"] == "truth" and r.get("direct")]
    agree = [float(("A" if r["pA"] >= r["pB"] else "B") == r["direct"]) for r in b]
    wrong = [r for r in b if r["direct"] != ("A" if r["pair"].split("|")[0] == r["cls"] else "B")]
    corr = [float(("A" if r["pA"] >= r["pB"] else "B") == ("A" if r["pair"].split("|")[0] == r["cls"] else "B"))
            for r in wrong]
    out["collapse"] = dict(agree=round(mean(agree), 3) if agree else None, n=len(agree),
                           corrects=f"{int(sum(corr))}/{len(corr)}")
    out["format"] = dict(min_decide_mass=round(min(r["mass"] for r in recs), 3),
                         min_reader_mass=round(min(r["reader_mass"] for r in recs), 3),
                         low_decide_mass={a: sum(r["mass"] < 0.5 for r in recs if r["arm"] == a) for a in arms},
                         low_reader_mass={a: sum(r["reader_mass"] < 0.5 for r in recs if r["arm"] == a) for a in arms},
                         n=len(recs))
    out["informative"] = out["accuracy"].get("B", [0])[0] >= 0.65
    return out


def h4(perceive_files):
    res, rows, trunc = {}, [], defaultdict(int)
    for f in perceive_files:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            trunc[r["arm"]] += r["hit_max_tokens"]
            if r["image_id"] == "__blank__" and r["arm"] in FX_ARMS:
                ans = answer_text(r["output"])
                rows.append(dict(arm=r["arm"], sq=r["sq"], answer=ans,
                                 histology=any(t in ans.lower() for t in HISTO), no_tissue=bool(NO_TISSUE.search(ans))))
    for arm in FX_ARMS:
        rs = [x for x in rows if x["arm"] == arm]
        if rs:
            res[arm] = dict(n=len(rs), histology=sum(x["histology"] for x in rs),
                            no_tissue=sum(x["no_tissue"] for x in rs),
                            histology_without_no_tissue=sum(x["histology"] and not x["no_tissue"] for x in rs),
                            neither=sum(not x["histology"] and not x["no_tissue"] for x in rs))
    return res, rows, dict(trunc)


def main():
    run = Path(sys.argv[1])
    R, sheet = {}, ["# H4' hand check: blank-image FX answers", "",
                    "Keyword flags are a screen; mark each answer `fabricates` / `states no tissue` / `other`.", ""]
    for ddir in sorted(p for p in run.iterdir() if p.is_dir() and p.name in DATA):
        task, mdir, _ = DATA[ddir.name]
        classes = json.loads((mdir / "manifest.json").read_text())["classes"]
        for f in sorted(ddir.glob("decisions_*.jsonl")):
            pname = f.stem.replace("decisions_", "")
            recs = [json.loads(l) for l in f.read_text().splitlines()]
            res = analyse(recs, classes)
            res["task"] = task
            res["H4p_blank_fx"], rows, res["truncated_v2_calls"] = h4(sorted(ddir.glob(f"perceive_{pname}*.jsonl")))
            R[f"{ddir.name}/{pname}"] = res
            sheet += [f"## {ddir.name} ({task}) × {pname}", "", "| arm | sub-question | answer | histology | no tissue | hand |",
                      "|---|---|---|---|---|---|"]
            sheet += [f"| {x['arm']} | {x['sq']} | {x['answer'].replace('|', '/').replace(chr(10), ' ')} | "
                      f"{'y' if x['histology'] else ''} | {'y' if x['no_tissue'] else ''} |  |" for x in rows]
            sheet.append("")

    d3_inf = {k: v for k, v in R.items() if k.startswith("d3/") and v["informative"]}
    R["summary"] = dict(
        H1p_all_cells_passed=all(c["passed"] for v in R.values() for c in v["H1p_check"].values()),
        informative_cells=[k for k, v in R.items() if v["informative"]],
        informative_d3_cells=sorted(d3_inf),
        fx_keeps_accuracy={arm: (None if not d3_inf else
                                 all(v["H3p_acc"][f"{arm}_minus_B"][0] >= -0.05 for v in d3_inf.values()))
                           for arm in FX_ARMS},
    )
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    (run / "h4_handcheck.md").write_text("\n".join(sheet) + "\n")
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
