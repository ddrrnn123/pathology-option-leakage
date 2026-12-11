"""Calibration robustness: build the extended probe images (lossless PNG)."""
import hashlib, json, math, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

OUT = C.ROOT / "outputs/calibration_robustness/probes"
SEEDS = [0, 1, 2, 3, 4]
NOISE_MU, NOISE_SD, SIGMA = 128.0, 30.0, 8.0


def gauss_blur(a, sigma):
    r = int(math.ceil(4 * sigma))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-x ** 2 / (2 * sigma ** 2)); k /= k.sum()
    out = np.empty_like(a)
    for ch in range(a.shape[2]):
        m = np.pad(a[:, :, ch], r, mode="symmetric")
        m = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, m)
        m = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, m)
        out[:, :, ch] = m
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for ds in C.DATASETS:
        meta = C.meta_of(ds)
        mdir = C.v3_run.DATA[ds][1]
        W, H = Image.open(mdir / meta["items"][0]["image"]).size
        acc = np.zeros((H, W, 3), np.float64)
        for it in meta["items"]:
            im = Image.open(mdir / it["image"]).convert("RGB")
            assert im.size == (W, H), (ds, it["id"], im.size)
            acc += np.asarray(im, np.float64)
        mean_img = acc / len(meta["items"])
        probes = {f"noise_s{s}": np.rint(np.clip(np.random.default_rng(s).normal(NOISE_MU, NOISE_SD, size=(H, W, 3)),
                                                 0, 255)).astype(np.uint8) for s in SEEDS}
        probes["dsmean"] = np.rint(np.clip(gauss_blur(mean_img, SIGMA), 0, 255)).astype(np.uint8)
        info[ds] = dict(size=[W, H], n_images_averaged=len(meta["items"]),
                        class_counts=dict(Counter(it["cls"] for it in meta["items"])),
                        unblurred_mean_rgb=mean_img.reshape(-1, 3).mean(0).tolist(),
                        unblurred_pixel_sd_rgb=mean_img.reshape(-1, 3).std(0).tolist(), probes={})
        for name, arr in probes.items():
            p = OUT / f"{ds}_{name}.png"
            Image.fromarray(arr, "RGB").save(p)
            back = np.asarray(Image.open(p).convert("RGB"))
            assert (back == arr).all()
            info[ds]["probes"][name] = dict(file=str(p.relative_to(C.ROOT)), sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                            mean_rgb=arr.reshape(-1, 3).mean(0).tolist(), sd_rgb=arr.reshape(-1, 3).std(0).tolist(),
                                            share_clipped=float(((arr == 0) | (arr == 255)).mean()))
        print(ds, info[ds]["size"], info[ds]["class_counts"],
              {n: [round(x, 1) for x in v["mean_rgb"] + v["sd_rgb"]] for n, v in info[ds]["probes"].items()}, flush=True)
    (OUT / "probes_info.json").write_text(json.dumps(dict(params=dict(seeds=SEEDS, noise_mu=NOISE_MU, noise_sd=NOISE_SD,
                                                                      blur_sigma_px=SIGMA, blur_truncate=4.0,
                                                                      padding="numpy symmetric"), datasets=info), indent=1))


if __name__ == "__main__":
    main()
