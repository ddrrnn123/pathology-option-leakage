"""Calibration robustness (post hoc): numeric checks and log-probability averaging."""
import json, math, sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
from p2_c2_analyse import boot_ci

OUT = C.ROOT / "outputs/calibration_robustness"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    num = dict(code_answers=dict(
        epsilon=("Prior floor only: q(c) = p(c) / max(p_cf(c), 1e-9) (explore_bc_fusion.py:74, explore_probe_analyse.py:62, "
                 "p4_test_analyse.py:68). No epsilon on the numerator and no clipping. Pair renormalisation "
                 "x/(x+y) falls back to 0.5 if x+y == 0; per-forward K-letter normalisation p_L/s falls back to 0.25 if s == 0 "
                 "(p2_bc_analyse.class_probs)."),
        dtype=("Model weights bfloat16 (torch_dtype='auto'; checkpoint config torch_dtype=bfloat16). Last-position logits are cast "
               ".float() before softmax, so the full-vocabulary softmax is float32 (p2_bc_run.py, explore_probe_run.py). Letter "
               "probabilities are written to JSON via .item() and every later step (K-letter normalisation, averaging, division, "
               "pair renormalisation) is Python float64 on CPU."),
        readout=("Softmax over the FULL vocabulary at the last position (after the 'Answer:' prefill); the probabilities of the "
                 "tokens ' A'..' D' are read. In class_probs each forward's 4 letter probabilities are then divided by their sum "
                 "(K = 4 letters on every dev set, all 4-class), averaged over 4 cyclic orders and 8 views. The division by "
                 "the prior and the pair renormalisation act on these K-normalised averages."),
    ))
    gray, scan, eq, logavg_recs, ratio_store, prior_l_all = {}, {}, {}, {}, {}, {}
    for ds in C.DATASETS:
        meta = C.meta_of(ds)
        classes = meta["classes"]
        P = C.stored_P(ds)
        prior = C.class_probs(P, "__blank__", classes, C.VIEWS)
        ids = {r["image_id"] for r in P.values()} - {"__blank__"}
        img_p = {it["id"]: C.class_probs(P, it["id"], classes, C.VIEWS) for it in meta["items"] if it["id"] in ids}
        raw = [x for r in P.values() if r["arm"] == "BC" for x in r["p"]]
        fwd = [f[c] for iid in list(img_p) + ["__blank__"] for f in C.forward_norm(P, iid, classes, C.VIEWS) for c in classes]
        gray[ds] = dict(classes=classes, p_cf=prior, min=min(prior.values()), argmin=min(prior, key=prior.get),
                        max=max(prior.values()), argmax=max(prior, key=prior.get),
                        floor_1e9_active=any(v < 1e-9 for v in prior.values()))
        rec = C.ratio_recs(meta, img_p, prior, "cal_stored")
        q = [img_p[i][c] / max(prior[c], 1e-9) for i in img_p for c in classes]
        pa = [r["pA"] for r in rec]
        bad = lambda xs: dict(nan=sum(math.isnan(x) for x in xs), inf=sum(math.isinf(x) for x in xs),
                              zero=sum(x == 0 for x in xs), n=len(xs), min=min(xs), max=max(xs))
        scan[ds] = dict(raw_letter_probs=bad(raw), forward_normalised=bad(fwd), image_pbar=bad([img_p[i][c] for i in img_p for c in classes]),
                        ratio_q=bad(q), pair_pA=bad(pa), pair_fallback_used=sum(
                            img_p[r["id"]][r["pair"].split("|")[0]] + img_p[r["id"]][r["pair"].split("|")[1]] == 0 for r in rec))
        img_lbar = {i: {c: math.log(img_p[i][c]) for c in classes} for i in img_p}
        rec_l = C.log_recs(meta, img_lbar, {c: math.log(prior[c]) for c in classes}, "cal_stored")
        assert [(r["id"], r["pair"]) for r in rec] == [(r["id"], r["pair"]) for r in rec_l]
        dev = max(abs(a["pA"] - b["pA"]) for a, b in zip(rec, rec_l))
        assert dev < 1e-6, (ds, dev)
        eq[ds] = dict(max_abs_dev_pA=dev, n_records=len(rec))
        img_l = {i: C.log_mean_probs(P, i, classes, C.VIEWS) for i in img_p}
        prior_l = C.log_mean_probs(P, "__blank__", classes, C.VIEWS)
        prior_l_all[ds] = prior_l
        ratio_store[ds] = rec
        logavg_recs[ds] = rec + C.log_recs(meta, img_l, prior_l, "cal_logavg")
    num["gray128_prior"] = gray
    num["nan_inf_zero_scan"] = scan
    num["step2a_equivalence"] = dict(per_set=eq, max_abs_dev=max(v["max_abs_dev_pA"] for v in eq.values()),
                                     tolerance=1e-6, passed=True)

    R, pooled, correct = C.evaluate(logavg_recs, ["cal_stored", "cal_logavg"])
    src = json.loads((C.ROOT / "outputs/analysis/probe.json").read_text())
    for ds in C.DATASETS:
        for k in range(3):
            assert abs(R[ds]["diff"]["cal_stored"][k] - src["datasets"][ds]["diff"]["cal_stored"][k]) < 1e-12, ds
    for k in range(3):
        assert abs(pooled["cal_stored"][k] - src["pooled"]["cal_stored"][k]) < 1e-12
    changed, tot = {}, [0, 0]
    for ds in C.DATASETS:
        a, b = correct[ds]["cal_stored"], correct[ds]["cal_logavg"]
        n = sum(a[u] != b[u] for u in a)
        changed[ds] = dict(changed=n, units=len(a), share=n / len(a))
        if ds in C.INFORMATIVE:
            tot[0] += n; tot[1] += len(a)
    changed["pooled_d1_d2_d3_n4"] = dict(changed=tot[0], units=tot[1], share=tot[0] / tot[1],
                                         mean_of_set_shares=mean(changed[d]["share"] for d in C.INFORMATIVE))
    lg = dict(definition=("per forward: K-letter-normalised prob, log; mean over 4 orders x 8 views (image and gray-128 "
                          "prior alike); s(c) = mean log p(c) - mean log p_cf(c); softmax over the offered pair."),
              unit_note=("unit = (image, unordered truth pair), as explore_probe_analyse; both calibrations are pair-order "
                         "symmetric, so a correctness flip on a unit equals a prediction flip."),
              prediction_changed=changed,
              per_set={ds: dict(acc_B=R[ds]["acc"]["B"], acc_cal_ratio=R[ds]["acc"]["cal_stored"],
                                acc_cal_logavg=R[ds]["acc"]["cal_logavg"], diff_ratio=R[ds]["diff"]["cal_stored"],
                                diff_logavg=R[ds]["diff"]["cal_logavg"], n_images=R[ds]["n_images"],
                                n_clusters=R[ds]["n_clusters"]) for ds in C.DATASETS},
              pooled=dict(ratio_original=pooled["cal_stored"], logavg=pooled["cal_logavg"],
                          logavg_minus_ratio=pooled["cal_logavg"][0] - pooled["cal_stored"][0]),
              gray128_logmean_prior=prior_l_all,
              checks=dict(cal_stored_reproduces_probe_json="exact (|d| < 1e-12, all sets and pooled)"))
    (OUT / "numeric_check.json").write_text(json.dumps(num, indent=1))
    (OUT / "logavg.json").write_text(json.dumps(lg, indent=1))
    print(json.dumps(dict(gray={d: (round(g["min"], 4), g["argmin"], round(g["max"], 4), g["argmax"]) for d, g in gray.items()},
                          eq=num["step2a_equivalence"]["max_abs_dev"],
                          scan={d: {k: (v["nan"], v["inf"], v["zero"], v["min"]) for k, v in s.items() if isinstance(v, dict)}
                                for d, s in scan.items()},
                          changed=changed, pooled=lg["pooled"]), indent=1))


if __name__ == "__main__":
    main()
