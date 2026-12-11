"""Re-run a frozen analysis in memory and keep every bootstrap distribution it draws."""
import builtins, contextlib, importlib, io, pathlib, random, sys
from statistics import mean

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in ("src/core", "src/calibration_robustness", "src/evaluator_robustness"):
    sys.path.insert(0, str(ROOT / p))

BOOT = 10_000
REGISTRY = []


def draws(groups_per_ds, seed):
    rng = random.Random(seed)
    est = mean(mean(v for g in G for v in g) for G in groups_per_ds)
    bs = []
    for _ in range(BOOT):
        bs.append(mean(mean([v for g in (rng.choice(G) for _ in G) for v in g]) for G in groups_per_ds))
    bs.sort()
    return est, bs


def _ci(est, bs, alpha):
    return [est, bs[int(alpha / 2 * BOOT)], bs[int((1 - alpha / 2) * BOOT) - 1]]


def _log(src, seed, alpha, est, bs, n_clusters):
    out = _ci(est, bs, alpha)
    REGISTRY.append(dict(src=src, seed=seed, alpha=alpha, est=out[0], lo=out[1], hi=out[2], draws=bs,
                         n_clusters=n_clusters))
    return out


def _by_slide(per_image, slide_of):
    by = {}
    for i, v in per_image.items():
        by.setdefault(slide_of[i], []).append(v)
    return [by[s] for s in sorted(by)]


def install():
    import confirm_analyse, explore_v2_trail, p2_c2_analyse, p4_test_analyse, explore_noleak, common
    orig = {}

    def cluster_ci_confirm(per_image, slide_of, stat=mean):
        if stat is not mean:
            return orig["cc"](per_image, slide_of, stat)
        G = _by_slide(per_image, slide_of)
        est, bs = draws([G], confirm_analyse.SEED)
        assert est == mean(list(per_image.values()))
        return _log("confirm_analyse.cluster_ci", confirm_analyse.SEED, 0.05, est, bs, [len(G)])

    def cluster_ci_trail(per_image, slide_of):
        G = _by_slide(per_image, slide_of)
        est, bs = draws([G], explore_v2_trail.SEED)
        return _log("explore_v2_trail.cluster_ci", explore_v2_trail.SEED, 0.05, est, bs, [len(G)])

    def boot_ci(groups_per_ds):
        est, bs = draws(groups_per_ds, p2_c2_analyse.SEED)
        return _log("p2_c2_analyse.boot_ci", p2_c2_analyse.SEED, 0.05, est, bs, [len(G) for G in groups_per_ds])

    def boot_seeded(groups_per_ds, seed, alpha=0.05):
        est, bs = draws(groups_per_ds, seed)
        return _log("boot(seed,alpha)", seed, alpha, est, bs, [len(G) for G in groups_per_ds])

    def boot_unrounded(groups_per_ds):
        est, bs = draws(groups_per_ds, p2_c2_analyse.SEED)
        return _log("common.boot_ci_unrounded", p2_c2_analyse.SEED, 0.05, est, bs, [len(G) for G in groups_per_ds])

    pairs = [(confirm_analyse.cluster_ci, cluster_ci_confirm), (explore_v2_trail.cluster_ci, cluster_ci_trail),
             (p2_c2_analyse.boot_ci, boot_ci), (p4_test_analyse.boot, boot_seeded), (explore_noleak.boot, boot_seeded),
             (common.boot_ci_unrounded, boot_unrounded)]
    orig["cc"] = confirm_analyse.cluster_ci
    return pairs


def _rebind(pairs):
    for m in list(sys.modules.values()):
        d = getattr(m, "__dict__", None)
        if not d:
            continue
        for k, v in list(d.items()):
            for o, n in pairs:
                if v is o:
                    d[k] = n


def run(module, argv, main_args=(), pre=None):
    REGISTRY.clear()
    pairs = install()
    mod = importlib.import_module(module)
    _rebind(pairs)
    if pre:
        pre()
    captured = {}
    w_text, w_bytes, o_open, o_mkdir = pathlib.Path.write_text, pathlib.Path.write_bytes, builtins.open, pathlib.Path.mkdir

    class Sink(io.StringIO):
        def __init__(self, name):
            super().__init__()
            self.name = name

        def close(self):
            captured[str(self.name)] = self.getvalue()
            super().close()

    def fake_open(file, mode="r", *a, **k):
        if any(c in mode for c in "wax"):
            return Sink(file)
        return o_open(file, mode, *a, **k)

    pathlib.Path.write_text = lambda self, s, *a, **k: captured.__setitem__(str(self), s)
    pathlib.Path.write_bytes = lambda self, s, *a, **k: captured.__setitem__(str(self), s)
    pathlib.Path.mkdir = lambda self, *a, **k: None
    o_popen = pathlib.Path.open
    pathlib.Path.open = lambda self, mode="r", *a, **k: fake_open(str(self), mode, *a, **k)
    builtins.open = fake_open
    old_argv = sys.argv
    sys.argv = [module + ".py"] + list(argv)
    try:
        with contextlib.redirect_stdout(io.StringIO()) as so:
            rc = mod.main(*main_args)
    finally:
        pathlib.Path.write_text, pathlib.Path.write_bytes, builtins.open, pathlib.Path.mkdir = w_text, w_bytes, o_open, o_mkdir
        sys.argv = old_argv
        pathlib.Path.open = o_popen
    return rc, captured, list(REGISTRY), so.getvalue()
