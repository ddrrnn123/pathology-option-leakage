"""Analyse the confirmatory study."""
import json, random, re, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blind_pilot import answer_text

ARMS = ["B", "BQ", "FL", "A"]
BOOT, SEED = 10000, 20261023


def p_truth(r, truth_cls):
    a, b = r["pair"].split("|")
    s = r["pA"] + r["pB"]
    pa = r["pA"] / s if s > 0 else 0.5
    return pa if a == truth_cls else 1 - pa


def cluster_ci(per_image, slide_of, stat=mean):
    by_slide = defaultdict(list)
    for i, v in per_image.items():
        by_slide[slide_of[i]].append(v)
    slides = sorted(by_slide)
    rng = random.Random(SEED)
    est = stat(list(per_image.values()))
    boots = []
    for _ in range(BOOT):
        vals = [v for s in (rng.choice(slides) for _ in slides) for v in by_slide[s]]
        boots.append(stat(vals))
    boots.sort()
    return [round(est, 4), round(boots[int(0.025 * BOOT)], 4), round(boots[int(0.975 * BOOT) - 1], 4)]


def analyse(recs, classes):
    real = [r for r in recs if r["cond"] == "real"]
    slide_of = {r["id"]: r["slide"] for r in real}
    by = defaultdict(lambda: defaultdict(list))
    for r in real:
        by[r["arm"]][r["id"]].append(r)
    out = dict(n_images=len(slide_of), n_slides=len(set(slide_of.values())))

    acc, pull, swap = {}, {}, {}
    for arm in ARMS:
        acc[arm], pull[arm] = {}, {}
        for iid, rs in by[arm].items():
            t = rs[0]["cls"]
            pairs = defaultdict(list)
            for r in rs:
                if r["kind"] == "truth":
                    pairs[frozenset(r["pair"].split("|"))].append(p_truth(r, t))
            if pairs:
                acc[arm][iid] = mean(float(mean(v) > 0.5) for v in pairs.values())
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
    acc["B_direct"] = {}
    for iid, rs in by["B"].items():
        t = rs[0]["cls"]
        v = [float(r.get("direct") == ("A" if r["pair"].split("|")[0] == t else "B"))
             for r in rs if r["kind"] == "truth"]
        acc["B_direct"][iid] = mean(v)

    sw = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["cond"] == "swap" and r["id"] in slide_of:
            sw[r["arm"]][r["id"]].append(p_truth(r, r["swap_class"]))
    for arm in ARMS:
        swap[arm] = {i: float(mean(v) > 0.5) for i, v in sw[arm].items() if len(v) == 2}

    out["accuracy"] = {a: cluster_ci(v, slide_of) for a, v in acc.items() if v}
    out["option_pull"] = {a: cluster_ci(v, slide_of) for a, v in pull.items() if v}
    out["swap_follow"] = {a: cluster_ci(v, slide_of) for a, v in swap.items() if v}

    def diff(d, x, y):
        common = [i for i in d[x] if i in d[y]]
        return cluster_ci({i: d[x][i] - d[y][i] for i in common}, slide_of) if common else None

    out["H1_pull_B_minus_FL"] = diff(pull, "B", "FL")
    out["H4_blinding_pull_BQ_minus_FL"] = diff(pull, "BQ", "FL")
    out["H4_decomposition_pull_B_minus_BQ"] = diff(pull, "B", "BQ")
    out["H3_acc_FL_minus_B"] = diff(acc, "FL", "B")
    out["H2_swap_FL_minus_B"] = diff(swap, "FL", "B")

    blank = [r for r in recs if r["cond"] == "blank"]
    out["blank"] = {}
    for arm in ARMS:
        rs = [r for r in blank if r["arm"] == arm]
        if not rs:
            continue
        ps = []
        for c in classes:
            on = [r["implied"][classes.index(c)] for r in rs if c in r["pair"].split("|")]
            off = [r["implied"][classes.index(c)] for r in rs if c not in r["pair"].split("|")]
            ps.append(mean(on) - mean(off))
        out["blank"][arm] = dict(pull=round(mean(ps), 4), histology=f"{sum(r['histology'] for r in rs)}/{len(rs)}",
                                 n=len(rs))

    b = [r for r in real if r["arm"] == "B" and r["kind"] == "truth" and r.get("direct")]
    agree = [float(("A" if r["pA"] >= r["pB"] else "B") == r["direct"]) for r in b]
    wrong = [r for r in b if r["direct"] != ("A" if r["pair"].split("|")[0] == r["cls"] else "B")]
    corr = [float(("A" if r["pA"] >= r["pB"] else "B") == ("A" if r["pair"].split("|")[0] == r["cls"] else "B"))
            for r in wrong]
    out["collapse"] = dict(agree=round(mean(agree), 3) if agree else None, n=len(agree),
                           corrects=f"{int(sum(corr))}/{len(corr)}")
    out["format"] = dict(min_decide_mass=round(min(r["mass"] for r in recs), 3),
                         min_reader_mass=round(min(r["reader_mass"] for r in recs), 3),
                         low_decide_mass=sum(r["mass"] < 0.5 for r in recs),
                         low_reader_mass=sum(r["reader_mass"] < 0.5 for r in recs), n=len(recs))

    b_acc = out["accuracy"].get("B", [0])[0]
    out["informative"] = b_acc >= 0.65
    h1 = out["H1_pull_B_minus_FL"]
    out["H1_cell"] = None if not h1 else dict(positive=h1[0] > 0, ci_excludes_0=h1[1] > 0)
    h2 = out["H2_swap_FL_minus_B"]
    out["H2_at_least_as_image_driven"] = None if not h2 else h2[1] > -0.05
    return out


def main():
    run = Path(sys.argv[1])
    R = {}
    for dsdir in sorted(p for p in run.iterdir() if p.is_dir()):
        meta = json.loads((Path(__file__).resolve().parents[2] / "data/splits/confirm" / dsdir.name / "manifest.json").read_text())
        for f in sorted(dsdir.glob("decisions_*.jsonl")):
            pname = f.stem.replace("decisions_", "")
            recs = [json.loads(l) for l in f.read_text().splitlines()]
            res = analyse(recs, meta["classes"])
            trunc = defaultdict(int)
            bq_letter = []
            for pp in dsdir.glob(f"perceive_{pname}*.jsonl"):
                for l in pp.read_text().splitlines():
                    r = json.loads(l)
                    trunc[r["arm"]] += r["hit_max_tokens"]
                    if r["arm"] == "BQ":
                        bq_letter.append(bool(re.fullmatch(r"\s*\(?[AB]\)?\.?\s*", answer_text(r["output"]))))
            res["truncated"] = dict(trunc)
            res["BQ_letter_only"] = round(mean(bq_letter), 3) if bq_letter else None
            res["H4_testable"] = res["BQ_letter_only"] is not None and res["BQ_letter_only"] <= 0.5
            R[f"{dsdir.name}/{pname}"] = res
    cells = [v for k, v in R.items() if k.endswith("patho-r1-7b") and v["informative"] and v["H1_cell"]]
    R["H1_decision"] = dict(
        informative_patho_cells=len(cells),
        supported=bool(cells) and any(c["H1_cell"]["ci_excludes_0"] for c in cells)
        and all(c["H1_cell"]["positive"] for c in cells))
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
