"""RIFT edit decision: registration, robust RGB correction and MLP (CPU)."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from .dataset import COPIES, META, RUNS, VIEWS, held, image_file
from .transforms import CONDITIONS, POST, align

OUT = RUNS / "ev_final"
G = np.array([0.299, 0.587, 0.114], np.float32)


def feats(d):
    from scipy import ndimage

    lab, n = ndimage.label(ndimage.binary_opening(d > 25, iterations=2))
    big = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1)).max() if n else 0
    return [
        (d > 25).mean(),
        (d > 12).mean(),
        big / d.size,
        np.percentile(d, 99.5) / 255,
        np.median(d) / 255,
    ]


def pix(r, q):
    a, b = (np.asarray(im.filter(ImageFilter.GaussianBlur(2)), np.float32) for im in (r, q))
    H = np.concatenate([a, np.ones_like(a[..., :1])], -1)
    X, Y = H.reshape(-1, 4)[::7], b.reshape(-1, 3)[::7]
    T = np.eye(4, 3, dtype=np.float32)
    res = np.abs((Y - X[:, :3]) @ G)
    free = ((Y > 3) & (Y < 252)).all(1)
    for _ in range(6):
        k = free & (res <= max(6.0, 2 * float(np.median(res))))
        if k.sum() < 500:
            break
        P = X[k].astype(np.float64)
        T = np.linalg.solve(
            P.T @ P + np.diag([1e3, 1e3, 1e3, 1.0]),
            P.T @ Y[k] + np.diag([1e3, 1e3, 1e3, 1.0]) @ np.eye(4, 3),
        ).astype(np.float32)
        res = np.abs(Y - np.clip(X @ T, 0, 255)).max(1)
    d = np.abs((b - a) @ G)
    e = np.abs((b - np.clip(H @ T, 0, 255)) @ G)
    return (
        feats(d)
        + feats(e)
        + [float(np.abs(T[:3] - np.eye(3)).mean()), float(np.abs(T[3]).mean()) / 255]
    )


def small(r, q):
    s = 512 / max(r.size)
    w = (round(r.size[0] * s), round(r.size[1] * s)) if s < 1 else r.size
    return r.resize(w, Image.BICUBIC), q.resize(w, Image.BICUBIC)


def edit_head(tr, X, T, seeds=(0, 1, 2), use=slice(None)):
    """X {copy: (n, 3, d)} for fitting, T {name: (m, 3, d)} -> P(edited) per name, mean of the seeds."""
    a = torch.tensor(np.concatenate([X[c][tr].reshape(-1, X[c].shape[-1])[:, use] for c in X]))
    y = torch.tensor(np.tile([0.0, 1.0, 1.0], len(a) // 3), dtype=torch.float32)
    mu, sd = a.mean(0), a.std(0) + 1e-3
    out = {k: 0.0 for k in T}
    for s in seeds:
        torch.manual_seed(s)
        net = torch.nn.Sequential(
            torch.nn.Linear(a.shape[1], 32),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(32, 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        for _ in range(600):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net((a - mu) / sd).squeeze(-1), y).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            for k, v in T.items():
                q = torch.tensor(v[..., use])
                out[k] = out[k] + torch.sigmoid(net((q - mu) / sd).squeeze(-1)).cpu().numpy() / len(
                    seeds
                )
    return out


def posted(i, p, condition, unaligned=False):
    name = ("na_" if unaligned else "") + condition
    return RUNS / "posts" / name / f"{META[i]['id']}_{VIEWS[p]}.png"


def process(i, condition, unaligned=False):
    import cv2

    cv2.setNumThreads(1)
    r = Image.open(image_file(i, 0)).convert("RGB")
    features = []
    for p in range(3):
        q = POST[condition](Image.open(image_file(i, p)).convert("RGB"))
        if not unaligned:
            q = align(q, r)
        resized = q if q.size == r.size else q.resize(r.size, Image.BICUBIC)
        resized.save(posted(i, p, condition, unaligned), compress_level=1)
        features.append(pix(*small(r, q if unaligned else resized)))
    return features


def prepare(conditions, workers, unaligned=False):
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for c in conditions:
            posted(0, 0, c, unaligned).parent.mkdir(parents=True, exist_ok=True)
            feats = list(pool.map(process, range(len(META)), repeat(c), repeat(unaligned), chunksize=4))
            np.savez(OUT / f"{'na' if unaligned else 'al'}_{c}.npz", E=np.array(feats, np.float32))
            print("prepared", c, len(feats), flush=True)


VARIANTS = {"full": ("al", 12), "wo_tone": ("al", 5), "wo_align": ("na", 12), "neither": ("na", 5)}


def fit(variant, conditions, split):
    torch.set_num_threads(3)
    tag, width = VARIANTS[variant]

    def load(c):
        with np.load(OUT / f"{tag}_{c}.npz") as d:
            return np.log(d["E"] + 1e-4).astype(np.float32)

    features = {c: load(c) for c in dict.fromkeys([*COPIES, *conditions])}
    train = {c: features[c] for c in COPIES}
    probs = {c: np.full((len(META), 3), np.nan) for c in conditions}
    for fold in range(5) if split == "cv" else [split]:
        tr, te = held(fold)
        test = {c: features[c][te] for c in conditions}
        for c, v in edit_head(tr, train, test, use=list(range(width))).items():
            probs[c][te] = v
        print("fit", variant, fold, flush=True)
    suffix = "" if split == "cv" else "_" + split
    np.savez(OUT / f"edit_{variant}{suffix}.npz", **probs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "fit"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reposts", action="store_true")
    parser.add_argument("--variant", choices=list(VARIANTS), default="full")
    parser.add_argument("--split", choices=["cv", "fix", "en2zh", "zh2en"], default="cv")
    args = parser.parse_args()
    extra = CONDITIONS if args.reposts else ()
    if args.step == "prepare":
        prepare(COPIES + extra, args.workers, VARIANTS[args.variant][0] == "na")
    else:
        fit(args.variant, ("c0",) + extra, args.split)


if __name__ == "__main__":
    main()
