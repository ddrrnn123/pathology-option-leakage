"""72B decision-model control analysis (prereg_20261109_reasoner_control §4-5)."""
import json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2_c2_run import SRC, PERCEIVER
from p2_c2_analyse import INFORMATIVE, load, per_image, boot_ci

ARMS = ["B", "A", "FX-L"]
REF4B = Path("outputs/runs/p2c2_20261109T210945Z")
LOW_MASS = 0.5


def check(rx, ref):
    k = lambda r: (r["id"], r["arm"], r["pair"], r["kind"])
    a = {k(r): r["ev_sha"] for r in rx}
    b = {k(r): r["ev_sha"] for r in ref if r["arm"] in ARMS}
    only_rx, only_4b = set(a) - set(b), set(b) - set(a)
    ev_diff = [x for x in set(a) & set(b) if a[x] != b[x]]
    return dict(records_rx=len(a), records_4b=len(b), only_rx=len(only_rx), only_4b=len(only_4b),
                evidence_differs=len(ev_diff), examples=sorted(only_rx | only_4b | set(ev_diff))[:5])


def groups(vals, slide_of):
    by = defaultdict(list)
    for i, v in vals.items():
        by[slide_of[i]].append(v)
    return [by[s] for s in sorted(by)]


def main():
    run = Path(sys.argv[1])
    ref_run = Path(sys.argv[2]) if len(sys.argv) > 2 else REF4B
    R = {"checks": {}, "datasets": {}, "pooled_informative": {}}
    data, fail = {}, False
    for ds in SRC:
        p = run / ds / "decisions_rx.jsonl"
        if not p.exists():
            print(f"{ds}: no output, skipped"); continue
        rx, ref = load(p), load(ref_run / ds / f"decisions_{PERCEIVER}.jsonl")
        c = check(rx, ref)
        R["checks"][ds] = c
        fail |= bool(c["only_rx"] or c["only_4b"] or c["evidence_differs"])
        data[ds] = (rx, ref)
    print(json.dumps(R["checks"], indent=1))
    if fail:
        print("CHECK FAILED: no numbers reported")
        (run / "analysis.json").write_text(json.dumps(R, indent=1))
        return 1
    G = defaultdict(list)
    for ds, (rx, ref) in data.items():
        acc_rx, slide_of = per_image(rx)
        acc_4b, _ = per_image([r for r in ref if r["arm"] in ARMS])
        imgs = sorted(set.intersection(*(set(acc_rx[x]) & set(acc_4b[x]) for x in ARMS)))
        q = {}
        for x in ARMS:
            q[f"72B:{x}-4B:{x}"] = {i: acc_rx[x][i] - acc_4b[x][i] for i in imgs}
        for x in ("FX-L", "A"):
            q[f"72B:{x}-B"] = {i: acc_rx[x][i] - acc_rx["B"][i] for i in imgs}
            q[f"4B:{x}-B"] = {i: acc_4b[x][i] - acc_4b["B"][i] for i in imgs}
            q[f"dGap {x}"] = {i: q[f"72B:{x}-B"][i] - q[f"4B:{x}-B"][i] for i in imgs}
        mass = {x: round(mean(r["mass"] < LOW_MASS for r in rx if r["arm"] == x), 4) for x in ARMS}
        d = dict(n_images=len(imgs), n_clusters=len({slide_of[i] for i in imgs}), informative=ds in INFORMATIVE,
                 acc_72b={x: round(mean(acc_rx[x][i] for i in imgs), 4) for x in ARMS},
                 acc_4b={x: round(mean(acc_4b[x][i] for i in imgs), 4) for x in ARMS},
                 low_mass_share_72b=mass, diff={})
        for name, v in q.items():
            g = groups(v, slide_of)
            d["diff"][name] = boot_ci([g])
            if ds in INFORMATIVE:
                G[name].append(g)
        R["datasets"][ds] = d
        print(f"== {ds} ({'informative' if d['informative'] else 'UNINFORMATIVE'}) n={len(imgs)}")
        print("   acc 72B " + "  ".join(f"{x} {v:.3f}" for x, v in d["acc_72b"].items()) +
              "   | 4B " + "  ".join(f"{x} {v:.3f}" for x, v in d["acc_4b"].items()) +
              f"   | 72B mass<{LOW_MASS} " + " ".join(f"{x} {v:.3f}" for x, v in mass.items()))
        for name, v in d["diff"].items():
            print(f"   {name:16s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    if all(ds in data for ds in INFORMATIVE):
        for name, g in G.items():
            R["pooled_informative"][name] = boot_ci(g)
        pf = R["pooled_informative"]
        gap4b, dg = pf["4B:FX-L-B"][0], pf["dGap FX-L"]
        half = abs(gap4b) / 2
        R["rule"] = dict(gap_4b=gap4b, half_gap=round(half, 4), dgap=dg,
                         reasoner_explains_part=dg[1] > 0, reasoner_not_main_bottleneck=dg[2] < half,
                         share_of_gap_closed=round(dg[0] / abs(gap4b), 3) if gap4b else None)
        print("== pooled informative (D1 D2 D3 N4)")
        for name, v in pf.items():
            print(f"   {name:16s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
        r = R["rule"]
        print(f"rule: dGap FX-L lower > 0 (reasoner explains part of the gap): {r['reasoner_explains_part']};  "
              f"dGap FX-L upper < |4B gap|/2 = {half:.3f} (reasoner not the main bottleneck): "
              f"{r['reasoner_not_main_bottleneck']};  share of gap closed (point): {r['share_of_gap_closed']}")
    (run / "analysis.json").write_text(json.dumps(R, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
