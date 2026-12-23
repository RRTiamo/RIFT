"""EditFact v3: statements, event-level folds and paired examples.

In every derived array p=0,1,2 indexes Q0, QB, QA in that order. Slot 3 was
the source caption in the construction pipeline and is not a training input.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RUNS = ROOT / "runs"
VIEWS = ("orig", "benign", "fake")
BASE = {0: "A0", 1: "A1", 2: "B0", 4: "B1"}
JS = list(BASE)
COPIES = ("c0", "c1", "c2", "c3", "c4")


def read(name):
    with (DATA / name).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]


META = read("groups.jsonl")
H = read("completions.jsonl")
SPLIT = np.array([m["split"] for m in META])
GRP = np.array([m["event_group"] for m in META])
ID = {m["id"]: i for i, m in enumerate(META)}
EXTRA = defaultdict(list)
for j, row in enumerate(H, 100):
    if j != row["j"] or row["kind"] not in ("both", "neither") or row["object"] not in ("A", "B"):
        raise ValueError(f"Invalid completion {j}")
    EXTRA[ID[row["id"]]].append(j)


def statement(i, j):
    if j in BASE:
        return META[i]["statements"][BASE[j]]
    if j < 100 or H[j - 100]["id"] != META[i]["id"]:
        raise KeyError((i, j))
    return H[j - 100]["text"]


def truth(i, p, j):
    if j >= 100:
        value = int(H[j - 100]["kind"] == "both")
        return value, value
    bits = META[i]["bits"]
    k = JS.index(j)
    return bits["R"][k], bits[("Q0", "QB", "QA")[p]][k]


def label(i, p, j):
    a, b = truth(i, p, j)
    return 0 if p == 0 else 1 + int(a != b)


def rows(groups, complete=True):
    return [
        (int(i), p, j) for i in groups for p in range(3) for j in JS + (EXTRA[i] if complete else [])
    ]


def own(p, j):
    """The edited object is the subject of an invariant completion."""
    return j >= 100 and p == {"A": 2, "B": 1}[H[j - 100]["object"]]


def folds(meta, seed=0):
    rng = np.random.default_rng(seed)
    lang_of = {m["event_group"]: m["lang"] for m in meta}
    f = {}
    for lg in ("zh", "en"):
        gs = sorted(g for g in lang_of if lang_of[g] == lg)
        rng.shuffle(gs)
        for i, g in enumerate(gs):
            f[g] = i % 5
    return np.array([f[m["event_group"]] for m in meta])


FOLD = folds(META)


def held(fold):
    if fold in ("en2zh", "zh2en"):
        lg = np.array([m["lang"] for m in META])
        tr, te = lg == fold[:2], lg == fold[-2:]
    elif fold == "fix":
        tr, te = SPLIT == "train", SPLIT == "test"
    else:
        te = FOLD == int(fold)
        tr = ~te
    if not tr.any() or not te.any() or set(GRP[te]) & set(GRP[tr]):
        raise ValueError(f"Empty or overlapping split: {fold}")
    return np.flatnonzero(tr), np.flatnonzero(te)


def image_file(i, p):
    return DATA / "images" / f"{META[i]['id']}_{VIEWS[p]}.jpg"


def check(images=False):
    samples = rows(range(len(META)))
    counts = Counter(label(*r) for r in samples)
    assert len(ID) == len(META) == 387 and len(set(GRP)) == 384
    assert Counter(SPLIT) == {"train": 280, "val": 29, "test": 78}
    assert all(len(set(SPLIT[GRP == g])) == 1 for g in set(GRP))
    assert len(H) == 930 and len(set(samples)) == len(samples) == 7434
    assert counts == {0: 2478, 1: 3408, 2: 1548}
    assert all(statement(i, j).strip() for i, p, j in samples)
    for k in range(5):
        held(k)
    if images:
        from PIL import Image

        for i, m in enumerate(META):
            for p, v in enumerate(VIEWS):
                with Image.open(image_file(i, p)) as im:
                    im.load()
                if p:
                    with Image.open(DATA / "masks" / f"{m['id']}_{v}.png") as im:
                        im.load()
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    samples = check(args.images)
    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(
                (
                    "id",
                    "event_group",
                    "split",
                    "fold",
                    "view",
                    "j",
                    "statement",
                    "truth_before",
                    "truth_after",
                    "label",
                )
            )
            for i, p, j in samples:
                writer.writerow(
                    (
                        META[i]["id"],
                        GRP[i],
                        SPLIT[i],
                        FOLD[i],
                        VIEWS[p],
                        j,
                        statement(i, j),
                        *truth(i, p, j),
                        label(i, p, j),
                    )
                )
    print(
        f"{len(ID)} groups, {len(set(GRP))} events, {len(samples)} samples; images checked: {args.images}"
    )


if __name__ == "__main__":
    main()
