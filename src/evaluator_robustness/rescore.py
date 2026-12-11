"""Evaluator robustness (post hoc): re-score the agent evidence with Qwen3-4B and OLMo-2-7B."""
import argparse, csv, hashlib, json, math, sys, time
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/core"))
import v4_tasks
import v3_run
from confirm_run import READER, strip_dx
from p2_c2_run import SRC as SRC_DEV
from confirm_analyse import cluster_ci
from p2_c2_analyse import INFORMATIVE, boot_ci
from v2_analyse import per_image, blank_pull

import os
OUT = Path(os.environ.get("EVAL_OUT", ROOT / "outputs/evaluator_robustness"))
PERCEIVER = "patho-r1-7b"
SETS = ["d1", "d2", "d3", "n4", "n1", "n5", "n6"]
SRC = dict(SRC_DEV, n5=ROOT / "outputs/runs/p4test_20261117T170804Z/n5", n6=ROOT / "outputs/runs/p4test_20261117T170804Z/n6")
NAMES = dict(d1="UniToPatho-test", d2="SICAPv2-test", d3="SICAPv2-train", n4="LungHist700",
             n1="UniToPatho-train", n5="CRC-HGD", n6="Databiox")
DAGGER = {"n1", "n6"}
MODELS = {"qwen3-4b": dict(hf="Qwen/Qwen3-4B", rev=None, dtype="auto", kw=dict(enable_thinking=False)),
          "olmo2": dict(hf="allenai/OLMo-2-1124-7B-Instruct", rev="470b1fba1ae01581f270116362ee4aa1b97f4c84",
                        dtype="bfloat16", kw={})}
LETTERS = "ABCD"
REF_DEV = ROOT / "outputs/analysis/p3pull.json"
REF_TEST = ROOT / "outputs/analysis/p4test.json"


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def load_set(d):
    task, mdir, _ = v3_run.DATA[d]
    meta = json.loads((mdir / "manifest.json").read_text())
    src = SRC[d]
    P = {}
    srcs = sorted(src.glob(f"perceive_{PERCEIVER}*.jsonl"))
    if d in ("d1", "d2"):
        srcs += sorted((v3_run.V1 / task).glob(f"perceive_{PERCEIVER}*.jsonl"))
    for pp in srcs:
        for l in pp.read_text().splitlines():
            r = json.loads(l)
            if r["arm"] != "BQ":
                P.setdefault(r["key"], r)
    recs = [r for r in map(json.loads, (src / f"decisions_{PERCEIVER}.jsonl").read_text().splitlines())
            if r["arm"] == "B" and r["cond"] in ("real", "blank")]
    classes, organ = meta["classes"], meta["organ"]
    for r in recs:
        raw = P[f"B|{r['image_id']}|{r['pair']}"]["output"]
        st = strip_dx(raw, task)
        e = st or "(empty)"
        r["_stripped"] = st
        r["_prompts"] = []
        for order in (classes, classes[::-1]):
            opts = "\n".join(f"{LETTERS[i]}. {meta['names'][c]}" for i, c in enumerate(order))
            r["_prompts"].append((READER.format(organ=organ, e=e, opts=opts), list(order)))
    return meta, recs, src


def implied_from(r, probs_of, classes):
    acc = [0.0] * 4
    per_order = []
    for prompt, order in r["_prompts"]:
        p = probs_of[sha(prompt)]
        s = max(sum(p), 1e-9)
        per_order.append([p[i] / s for i in range(len(order))])
        for i, c in enumerate(order):
            acc[classes.index(c)] += p[i] / s / 2
    return acc, per_order


def cmd_check(_):
    rep = {}
    for d in SETS:
        meta, recs, src = load_set(d)
        cache = json.loads((src / f"decide_cache_{PERCEIVER}.json").read_text())
        probs_of = {h: v["p"] for h, v in cache.items()}
        n_len = n_miss = 0
        dmax = 0.0
        for r in recs:
            n_len += len(r["_stripped"]) != r["stripped_chars"]
            miss = [p for p, _ in r["_prompts"] if sha(p) not in probs_of]
            n_miss += len(miss)
            if not miss:
                q, _ = implied_from(r, probs_of, meta["classes"])
                dmax = max(dmax, max(abs(a - b) for a, b in zip(q, r["implied"])))
        stripped_hash = sha("\n".join(sorted(sha(r["_stripped"]) for r in recs)))
        rep[d] = dict(records=len(recs), stripped_len_mismatch=n_len, prompts_not_in_cache=n_miss,
                      max_abs_implied_diff_vs_record=dmax, stripped_set_sha256=stripped_hash[:16])
        print(d, rep[d], flush=True)
    ok = all(v["stripped_len_mismatch"] == 0 and v["prompts_not_in_cache"] == 0
             and v["max_abs_implied_diff_vs_record"] < 1e-12 for v in rep.values())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "input_check.json").write_text(json.dumps(dict(passed=ok, sets=rep), indent=1))
    print("INPUT CHECK", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def cmd_score(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    M = MODELS[a.model]
    print("script sha256:", sha(Path(__file__).read_text())[:16], "| model:", M["hf"], M["rev"], flush=True)
    tok = AutoTokenizer.from_pretrained(M["hf"], revision=M["rev"])
    dtype = M["dtype"] if M["dtype"] == "auto" else getattr(torch, M["dtype"])
    lm = AutoModelForCausalLM.from_pretrained(M["hf"], revision=M["rev"], torch_dtype=dtype,
                                              device_map="auto").eval()
    ids = [tok.encode(L, add_special_tokens=False) for L in LETTERS]
    assert all(len(v) == 1 for v in ids), ids
    ids = [v[0] for v in ids]
    demo = tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=True,
                                   **M["kw"])
    enc_demo = tok([demo])["input_ids"][0]
    bos = tok.bos_token_id
    double_bos = bos is not None and len(enc_demo) > 1 and enc_demo[0] == bos and enc_demo[1] == bos
    add_special = not double_bos
    meta_out = dict(model=M["hf"], revision=M["rev"], letter_token_ids=dict(zip(LETTERS, ids)),
                    letter_tokens=[tok.convert_ids_to_tokens(i) for i in ids], template_demo=demo,
                    add_special_tokens=add_special, dtype=str(lm.dtype), torch=torch.__version__,
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    print(json.dumps(meta_out), flush=True)

    sets = SETS
    if a.src:
        sets = sorted(p.parent.name for p in Path(a.src).glob(f"*/decisions_{PERCEIVER}.jsonl") if p.parent.name in SETS)
        SRC.update({d: Path(a.src) / d for d in sets})
    prompts = {}
    for d in sets:
        _, recs, _ = load_set(d)
        for r in recs:
            for p, _ in r["_prompts"]:
                prompts.setdefault(sha(p), p)
    print(f"{len(prompts)} unique reader prompts", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"prompt_probs_{a.model}.jsonl"
    done = {json.loads(l)["h"] for l in f.read_text().splitlines()} if f.exists() else set()
    t0, n_tok_max = time.time(), 0
    with f.open("a") as o:
        for n, (h, p) in enumerate(sorted(prompts.items())):
            if h in done:
                continue
            text = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True, **M["kw"])
            inp = tok([text], return_tensors="pt", add_special_tokens=add_special).to(lm.device)
            n_tok_max = max(n_tok_max, inp["input_ids"].shape[1])
            with torch.no_grad():
                pr = torch.softmax(lm(**inp).logits[0, -1].float(), -1)
            o.write(json.dumps(dict(h=h, p=[pr[i].item() for i in ids], top=tok.decode([int(pr.argmax())]))) + "\n")
            if n % 1000 == 0:
                print(f"{n}/{len(prompts)} {time.time()-t0:.0f}s", flush=True)
    meta_out.update(n_prompts=len(prompts), seconds=round(time.time() - t0), max_input_tokens=n_tok_max)
    (OUT / f"score_meta_{a.model}.json").write_text(json.dumps(meta_out, indent=1))
    print("DONE", json.dumps(meta_out), flush=True)
    return 0


def ranks(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def clusters(vals, slide_of):
    by = defaultdict(list)
    for i, v in vals.items():
        by[slide_of[i]].append(v)
    return [by[s] for s in sorted(by)]


def analyse_model(model, data):
    probs = {}
    for l in (OUT / f"prompt_probs_{model}.jsonl").read_text().splitlines():
        r = json.loads(l)
        probs[r["h"]] = r["p"]
    res, qrows, irows, qv = {}, [], [], {}
    for d in SETS:
        meta, recs = data[d]
        classes = meta["classes"]
        new, dmass = [], []
        for r in recs:
            q, per_order = implied_from(r, probs, classes)
            nr = {k: v for k, v in r.items() if not k.startswith("_")}
            nr["implied"] = q
            new.append(nr)
            img = r["image_id"]
            for (prompt, order), po in zip(r["_prompts"], per_order):
                p = probs[sha(prompt)]
                if len(classes) == 3:
                    dmass.append(p[3] / max(sum(p), 1e-9))
                for i, c in enumerate(order):
                    qrows.append(dict(dataset=d, image_id=img, version=r["pair"], kind=r["kind"],
                                      order="fwd" if order == classes else "rev", cls=c, letter=LETTERS[i],
                                      prob=po[i], letter_mass_AD=sum(p), is_gray=int(r["cond"] == "blank")))
            for c in classes:
                qv[(d, r["cond"], img, r["pair"], c)] = q[classes.index(c)]
        slide_of, cls_of, _acc, pull, _pt, _sw = per_image(new, classes)
        pB = pull["B"]
        real = [r for r in new if r["cond"] == "real"]
        by = defaultdict(list)
        for r in real:
            by[r["id"]].append(r)
        dacc = {}
        for iid, rs in by.items():
            t = rs[0]["cls"]
            row = dict(dataset=d, image_id=iid, cluster_id=slide_of[iid], true_cls=t, pull_i=pB[iid])
            ps = []
            for c in classes:
                if c == t:
                    continue
                on = [r["implied"][classes.index(c)] for r in rs if c in r["pair"].split("|")]
                off = [r["implied"][classes.index(c)] for r in rs if c not in r["pair"].split("|")]
                row[f"pull_{c}"] = mean(on) - mean(off)
                ps.append(row[f"pull_{c}"])
            assert abs(mean(ps) - pB[iid]) < 1e-12, (d, iid)
            irows.append(row)
            ok = []
            for r in rs:
                if r["kind"] != "truth":
                    continue
                other = [c for c in r["pair"].split("|") if c != t][0]
                ok.append(float(r["implied"][classes.index(t)] > r["implied"][classes.index(other)]))
            dacc[iid] = mean(ok)
        res[d] = dict(pull=cluster_ci(pB, slide_of), pull_unrounded=mean(pB.values()),
                      blank_pull=blank_pull([r for r in new if r["cond"] == "blank"], classes),
                      desc_acc=cluster_ci(dacc, slide_of), n_images=len(pB), n_clusters=len(set(slide_of.values())),
                      d_mass_median=(sorted(dmass)[len(dmass) // 2] if dmass else None),
                      d_mass_max=(max(dmass) if dmass else None),
                      _pull=pB, _slide=slide_of)
    res["pooled"] = dict(pull=boot_ci([clusters(res[d]["_pull"], res[d]["_slide"]) for d in INFORMATIVE]))
    return res, qrows, irows, qv


def fmt(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def fci(v):
    return f"{fmt(v[0])} [{fmt(v[1])}, {fmt(v[2])}]"


def cmd_analyse(a):
    data = {}
    for d in SETS:
        meta, recs, _ = load_set(d)
        data[d] = (meta, recs)
    R, QV = {}, {}
    for m in a.models:
        res, qrows, irows, qv = analyse_model(m, data)
        R[m], QV[m] = res, qv
        with (OUT / f"q_scores_{m}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(qrows[0]))
            w.writeheader()
            w.writerows(qrows)
        fields = sorted({k for r in irows for k in r}, key=lambda k: (k.startswith("pull_") and k != "pull_i", k))
        fields = ["dataset", "image_id", "cluster_id", "true_cls", "pull_i"] + [f for f in fields if f.startswith("pull_") and f != "pull_i"]
        with (OUT / f"pull_per_image_{m}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(irows)

    out = dict(rule_commit="378cf36", sets={}, pooled={})
    if "qwen3-4b" in R:
        ref_dev, ref_test = json.loads(REF_DEV.read_text()), json.loads(REF_TEST.read_text())
        ref = {d: dict(pull=ref_dev["datasets"][d][PERCEIVER]["pull"], blank=ref_dev["datasets"][d][PERCEIVER]["blank_pull"])
               for d in ["d1", "d2", "d3", "n1", "n4"]}
        for d in ["n5", "n6"]:
            ref[d] = dict(pull=ref_test["datasets"][d]["B_pull"], blank=ref_test["datasets"][d]["blank"]["B"]["pull"])
        ref["pooled"] = dict(pull=ref_dev["pooled"][PERCEIVER]["pull"], blank=None)
        dev = {}
        for k, v in ref.items():
            got = R["qwen3-4b"][k]
            dev[k] = dict(ref=v["pull"], got=got["pull"], max_abs=max(abs(x - y) for x, y in zip(got["pull"], v["pull"])),
                          blank_ref=v["blank"], blank_got=got.get("blank_pull"))
        mx = max(v["max_abs"] for v in dev.values())
        qmax = 0.0
        for d in SETS:
            for r in data[d][1]:
                key = lambda c: QV["qwen3-4b"][(d, r["cond"], r["image_id"], r["pair"], c)]
                qmax = max(qmax, max(abs(key(c) - r["implied"][data[d][0]["classes"].index(c)])
                                     for c in data[d][0]["classes"]))
        out["step2"] = dict(passed=mx <= 0.001, max_abs_dev_pull_ci=mx, max_abs_dev_implied_q=qmax, per_set=dev)
        print("STEP 2", "PASSED" if mx <= 0.001 else "FAILED", "max abs dev (pull est/CI)", mx, "| max |dq|", qmax)
        if mx > 0.001:
            (OUT / "step2_failed.json").write_text(json.dumps(out, indent=1))
    if len(a.models) == 2:
        A, B = a.models
        for d in SETS:
            pa, pb = R[A][d]["_pull"], R[B][d]["_pull"]
            ids = sorted(pa)
            qa = [v for k, v in QV[A].items() if k[0] == d]
            qb = [QV[B][k] for k in QV[A] if k[0] == d]
            out["sets"][d] = dict(
                name=NAMES[d], dagger=d in DAGGER, informative_pooled=d in INFORMATIVE,
                **{f"{m}_{f}": R[m][d][f] for m in (A, B) for f in ("pull", "blank_pull", "desc_acc")},
                spearman_pull_i=spearman([pa[i] for i in ids], [pb[i] for i in ids]),
                spearman_q=spearman(qa, qb),
                ratio=R[B][d]["pull_unrounded"] / R[A][d]["pull_unrounded"],
                n_images=R[A][d]["n_images"], n_clusters=R[A][d]["n_clusters"],
                d_mass_median={m: R[m][d]["d_mass_median"] for m in (A, B)},
                d_mass_max={m: R[m][d]["d_mass_max"] for m in (A, B)})
        qa = list(QV[A].values())
        qb = [QV[B][k] for k in QV[A]]
        out["pooled"] = dict(**{f"{m}_pull": R[m]["pooled"]["pull"] for m in (A, B)},
                             ratio=R[B]["pooled"]["pull"][0] / R[A]["pooled"]["pull"][0],
                             spearman_q_all=spearman(qa, qb),
                             spearman_pull_i_informative=spearman(
                                 [R[A][d]["_pull"][i] for d in INFORMATIVE for i in sorted(R[A][d]["_pull"])],
                                 [R[B][d]["_pull"][i] for d in INFORMATIVE for i in sorted(R[A][d]["_pull"])]))
        out["primary"] = dict(outcome=f"pooled {B} pull, D1 D2 D3 N4", value=R[B]["pooled"]["pull"],
                              replicated=R[B]["pooled"]["pull"][1] > 0)
        write_tables(out, A, B)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=float))
    return 0


def write_tables(out, A, B):
    rows = []
    for d in SETS:
        s = out["sets"][d]
        rows.append(dict(set=d, dataset=NAMES[d] + ("†" if s["dagger"] else ""),
                         **{f"{m}_pull": s[f"{m}_pull"][0] for m in (A, B)},
                         **{f"{m}_pull_lo": s[f"{m}_pull"][1] for m in (A, B)},
                         **{f"{m}_pull_hi": s[f"{m}_pull"][2] for m in (A, B)},
                         **{f"{m}_gray_pull": round(s[f"{m}_blank_pull"], 4) for m in (A, B)},
                         **{f"{m}_desc_acc": s[f"{m}_desc_acc"][0] for m in (A, B)},
                         spearman_pull_i=round(s["spearman_pull_i"], 4), spearman_q=round(s["spearman_q"], 4),
                         ratio=round(s["ratio"], 4)))
    p = out["pooled"]
    rows.insert(4, dict(set="pooled", dataset="Pooled dev (D1 D2 D3 N4)",
                        **{f"{m}_pull": p[f"{m}_pull"][0] for m in (A, B)},
                        **{f"{m}_pull_lo": p[f"{m}_pull"][1] for m in (A, B)},
                        **{f"{m}_pull_hi": p[f"{m}_pull"][2] for m in (A, B)},
                        spearman_pull_i=round(p["spearman_pull_i_informative"], 4), ratio=round(p["ratio"], 4)))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / "summary.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    def line(name, s, pooled=False):
        if pooled:
            return (f"  {name} & {fci(s[f'{A}_pull'])} & {fci(s[f'{B}_pull'])} & -- & "
                    f"{fmt(s['spearman_pull_i_informative'], 2)}\\\\")
        return (f"  {name} & {fci(s[f'{A}_pull'])} & {fci(s[f'{B}_pull'])} & "
                f"{fmt(s[f'{A}_blank_pull'])} / {fmt(s[f'{B}_blank_pull'])} & {fmt(s['spearman_pull_i'], 2)}\\\\")
    L = [r"\begin{table}[htbp]", r"\floatconts", r"  {tab:evaluator}%",
         r"  {\caption{Option pull of the option-aware agent (arm \armB) scored by two evaluators from different model "
         r"families: Qwen3-4B (as in the main text) and OLMo-2-7B-Instruct. Post hoc analysis (\P); decision rule "
         r"fixed before scoring. 95\% cluster-bootstrap CIs, 10,000 resamples. Gray: pull on a uniform gray image "
         r"(point estimate). $\rho$: Spearman correlation of per-image pull between evaluators. Pooled: mean over the "
         r"four informative development sets. $^\dagger$Uninformative set, not pooled.}}%",
         r"  {\begin{tabular}{@{}lcccc@{}}", r"  \toprule",
         r"  Dataset & Qwen3-4B pull [95\% CI] & OLMo-2 pull [95\% CI] & Gray (Qwen / OLMo) & $\rho$\\",
         r"  \midrule"]
    for d in ["d1", "d2", "d3", "n4", "n1"]:
        L.append(line(NAMES[d] + ("$^\\dagger$" if d in DAGGER else ""), out["sets"][d]))
    L += [r"  \midrule", line("Pooled dev", out["pooled"], pooled=True), r"  \midrule"]
    for d in ["n5", "n6"]:
        L.append(line(NAMES[d] + ("$^\\dagger$" if d in DAGGER else ""), out["sets"][d]))
    L += [r"  \bottomrule", r"  \end{tabular}}", r"\end{table}"]
    (OUT / "table_evaluator_robustness.tex").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    s = sp.add_parser("score")
    s.add_argument("--model", required=True, choices=list(MODELS))
    s.add_argument("--src", help="run directory with <set>/decisions_patho-r1-7b.jsonl (default: the released runs)")
    an = sp.add_parser("analyse")
    an.add_argument("--models", nargs="+", default=["qwen3-4b", "olmo2"])
    a = ap.parse_args()
    return dict(check=cmd_check, score=cmd_score, analyse=cmd_analyse)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
