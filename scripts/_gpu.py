"""Shared dispatch for scripts 01-04"""
import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV = ["d1", "d2", "d3", "n1", "n4"]
DATASETS = {"unitopatho-test": ("d1", "unitopatho"), "sicapv2-test": ("d2", "sicapv2"), "sicapv2-train": ("d3",),
            "unitopatho-train": ("n1",), "lunghist700": ("n4",), "crc-hgd": ("n5",), "databiox": ("n6",)}


def restrict(cmd, ds):
    for flag in ("--data", "--dataset"):
        if flag in cmd:
            i = j = cmd.index(flag) + 1
            while j < len(cmd) and not cmd[j].startswith("--"):
                j += 1
            keep = [v for v in cmd[i:j] if v in DATASETS[ds]]
            return cmd[:i] + keep + cmd[j:] if keep else None
    return cmd


def dispatch(table, doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="experiments/stages:\n" + "\n".join(
                                     f"  {e:20s} {s:9s} {d}" for (e, s), (_, d) in table.items()))
    ap.add_argument("--experiment", required=True, choices=sorted({e for e, _ in table}))
    ap.add_argument("--stage", default=None, help="default: every stage of the experiment, in order")
    ap.add_argument("--dataset", choices=list(DATASETS), help="default: every dataset of the experiment")
    ap.add_argument("--out", required=True, type=Path, help="new run directory, e.g. runs/")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    a, extra = ap.parse_known_args()
    keys = [k for k in table if k[0] == a.experiment and (a.stage is None or k[1] == a.stage)]
    if not keys:
        ap.error(f"no stage {a.stage!r} for {a.experiment}")
    if a.out.resolve().is_relative_to((ROOT / "outputs/runs").resolve()):
        ap.error("--out must not be inside outputs/runs (released outputs)")
    cmds = [c for k in keys for c in table[k][0](str(a.out))]
    if a.dataset:
        cmds = [c for c in (restrict(c, a.dataset) for c in cmds) if c]
        if not cmds:
            ap.error(f"{a.dataset} is not part of {a.experiment}")
    for cmd in cmds:
        cmd = [sys.executable, *cmd, *extra]
        print("$", " ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True, env=dict(os.environ, TOKENIZERS_PARALLELISM="false",
                                                        EVAL_OUT=str(a.out.resolve())))
