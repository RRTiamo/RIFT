"""Compose image and statement decisions, then score complete held-out groups."""

import argparse
import json

import numpy as np

from .dataset import GRP, META, RUNS, SPLIT, held, label, own, rows
from .transforms import CONDITIONS


def compose(edit, z):
    """Column order: unedited, benign edit, factual tampering."""
    if edit is None:
        if z.shape[1] != 3:
            raise ValueError("Direct classification needs three logits")
        return z.argmax(1)
    if not np.isfinite(edit).all() or np.any((edit < 0) | (edit > 1)):
        raise ValueError("Invalid edit probabilities")
    if z.shape[1] == 3:
        change = 1 / (1 + np.exp(-(z[:, 2] - z[:, 1])))
    elif z.shape[1] == 2:
        a, b = (1 / (1 + np.exp(-z))).T
        change = a * (1 - b) + b * (1 - a)
    else:
        raise ValueError("Expected two truth logits or three answer scores")
    return np.stack([1 - edit, edit * (1 - change), edit * change], axis=1).argmax(1)


def predict(name, seed, condition, split, edit, folder=RUNS):
    samples = []
    logits = []
    for k in range(5) if split == "cv" else [split]:
        suffix = "" if condition == "c0" else "@" + condition
        path = folder / "pred" / f"w3_{name}_f{k}_s{seed}{suffix}.npz"
        with np.load(path) as d:
            keys = list(zip(d["i"], d["p"], d["j"], strict=True))
            expected = rows(held(k)[1])
            if len(keys) != len(expected) or set(keys) != set(expected):
                raise ValueError(f"Missing, repeated or wrong-fold predictions in {path}")
            z = d["z"].astype(float)
            if len(z) != len(keys) or not np.isfinite(z).all():
                raise ValueError(f"Bad logits: {path}")
            samples.extend(keys)
            logits.append(z)
    e = None
    if edit != "direct":
        suffix = "" if split == "cv" else "_" + split
        i, p, _ = np.asarray(samples).T
        with np.load(folder / "ev_final" / f"edit_{edit}{suffix}.npz") as d:
            e = d[condition][i, p]
    return samples, compose(e, np.concatenate(logits))


def f1(matrix):
    diag = np.diagonal(matrix, axis1=-2, axis2=-1)
    return (2 * diag / np.maximum(1, matrix.sum(-1) + matrix.sum(-2))).mean(-1) * 100


def metrics(samples, pred, n_boot=10000, test_only=False):
    i, p, j = np.asarray(samples).T
    y = np.array([label(*r) for r in samples])
    mask = SPLIT[i] == "test" if test_only else np.ones(len(samples), dtype=bool)
    if not mask.any():
        raise ValueError("No samples in this subset")
    events, g = np.unique(GRP[i[mask]], return_inverse=True)
    c = np.zeros((len(events), 3, 3), dtype=np.int64)
    np.add.at(c, (g, y[mask], pred[mask]), 1)
    total = c.sum(0)
    photo = i * 3 + p
    ok = np.ones(len(META) * 3, dtype=bool)
    np.logical_and.at(ok, photo[mask], pred[mask] == y[mask])
    kept = mask & np.array([own(view, slot) for view, slot in zip(p, j)])
    result = {
        "samples": int(mask.sum()),
        "events": len(events),
        "F1": float(f1(total)),
        "photo": float(100 * ok[np.unique(photo[mask])].mean()),
        "changed": float(100 * total[2, 2] / total[2].sum()),
        "kept": float(100 * (pred[kept] == 1).mean()),
        "fa": float(100 * (1 - total[0, 0] / total[0].sum())),
    }
    if n_boot:
        n = len(events)
        weights = np.random.default_rng(0).multinomial(n, [1 / n] * n, n_boot)
        boot = f1(np.tensordot(weights, c, axes=1))
        result["F1_ci"] = np.percentile(boot, [2.5, 97.5]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="rift")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--edit", choices=("full", "wo_tone", "wo_align", "neither", "direct"))
    parser.add_argument("--split", choices=("cv", "fix", "en2zh", "zh2en"), default="cv")
    parser.add_argument(
        "--test-only", action="store_true", help="Report the fixed test subset of CV predictions"
    )
    parser.add_argument("--reposts", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=10000)
    args = parser.parse_args()
    if args.test_only and args.split != "cv":
        parser.error("--test-only filters the CV predictions")
    edit = args.edit or {"rift_na": "wo_align", "noref": "direct"}.get(args.name, "full")

    def score(c):
        samples, pred = predict(args.name, args.seed, c, args.split, edit)
        return metrics(samples, pred, args.bootstrap if c == "c0" else 0, args.test_only)

    scores = score("c0")
    if args.reposts:
        results = {c: score(c) for c in CONDITIONS}
        for key in ("F1", "fa"):
            scores[key + "_repost"] = float(np.mean([r[key] for r in results.values()]))
        scores["per_cond"] = results
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
