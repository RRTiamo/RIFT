"""Regenerate and screen additional statements without changing the released labels."""

import argparse
import json
import re
from collections import defaultdict

import numpy as np
import torch

from .dataset import GRP, META, RUNS
from .verifier import ASK, WORK, Coll, answer, load, loader, picture

Q = (
    "Two statements describe the same object in a news photo in two alternative states.\nObject: {o}\nS1: {a}\nS2: {b}\nWrite two new short statements about this same object, "
    'in the same language and style as S1.\n"both": more general, true no matter whether S1 or S2 is the case. It must name the object or its place, and must not mention the aspect in which '
    'S1 and S2 differ.\n"neither": gives that differing aspect a third value, clearly different from S1 and from S2, so it is false in either case.\nExamples:\n'
    'S1: 背景有蓝色防水布。 S2: 背景有红色防水布。 -> {{"both": "背景有一块防水布。", "neither": "背景有黄色防水布。"}}\n'
    'S1: A yellow crane truck is parked on the right roadside. S2: A black sedan is parked on the right roadside. -> {{"both": "A vehicle is parked on the right roadside.", "neither": "A white ambulance is parked on the right roadside."}}\n'
    "Answer with the JSON object only."
)
EDITED = {"A": 2, "B": 1}
CANDIDATES = RUNS / "candidates.json"


def prompt(m, k):
    field = "fact_object" if k == "A" else "benign_object"
    return Q.format(o=m[field], a=m["statements"][k + "0"], b=m["statements"][k + "1"])


@torch.inference_mode()
def generate(model, path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(path)
    processor.tokenizer.padding_side = "left"
    items = [(i, k) for i in range(len(META)) for k in "AB"]
    out = []
    for n in range(0, len(items), 48):
        batch = items[n : n + 48]
        prompts = [
            processor.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": prompt(META[i], k)}]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i, k in batch
        ]
        enc = processor.tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
        seq = model.generate(**enc, max_new_tokens=110, do_sample=False)
        answers = processor.tokenizer.batch_decode(
            seq[:, enc.input_ids.shape[1] :], skip_special_tokens=True
        )
        for (i, k), text in zip(batch, answers):
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if not match:
                continue
            try:
                d = json.loads(match.group())
                out.extend(
                    [
                        {"i": i, "k": k, "kind": t, "text": str(d[t]).strip()}
                        for t in ("both", "neither")
                    ]
                )
            except (ValueError, KeyError, TypeError):
                print("Malformed answer for", META[i]["id"], k)
    return out


class Check(Coll):
    def pack(self, batch):
        return self.enc([([picture(i, p, "c0")], ASK.format(t=t)) for i, p, t in batch])


@torch.inference_mode()
def verify(model, path, ids, cells, intern=False):
    if not cells:
        return np.array([])
    coll = Check(path)
    width = 16 if intern else 32
    if intern:
        coll.enc([([picture(cells[0][0], -1, "c0")], "x")])
        coll.proc.image_processor.max_patches = 4
    batches = [cells[k : k + width] for k in range(0, len(cells), width)]
    return (
        torch.cat([answer(model, b, ids, False).cpu() for b in loader(batches, coll.pack, WORK)])
        .sigmoid()
        .numpy()
    )


def views(rows):
    return [(r["i"], p, r["text"]) for r in rows for p in (-1, EDITED[r["k"]])]


def unrelated(rows):
    rng = np.random.default_rng(11)
    for j, r in enumerate(rows):
        i = r["i"]
        other = [
            int(o)
            for o in rng.permutation(len(META))[:12]
            if GRP[o] != GRP[i] and META[o]["lang"] == META[i]["lang"]
        ]
        for o in other[:2]:
            yield j, (o, -1, r["text"])


def agree(kind, v):
    return all(x > 0.5 for x in v) if kind == "both" else all(x < 0.5 for x in v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["first", "second"])
    args = parser.parse_args()
    RUNS.mkdir(exist_ok=True)
    if args.step == "first":
        m, path, ids = load("qwen8b", "frozen", train=False)
        m.eval()
        rows = generate(m, path)
        scores = verify(m, path, ids, views(rows)).reshape(-1, 2)
        far = list(unrelated(rows))
        checks = verify(m, path, ids, [cell for j, cell in far])
        hits = defaultdict(list)
        for (j, _), v in zip(far, checks, strict=True):
            hits[j].append(bool(v > 0.5))
        for j, (r, v) in enumerate(zip(rows, scores, strict=True)):
            r.update(ok=agree(r["kind"], v) and not (hits[j] and all(hits[j])))
        CANDIDATES.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    else:
        rows = json.loads(CANDIDATES.read_text(encoding="utf8"))
        m, path, ids = load("intern8b", "frozen", train=False)
        m.eval()
        scores = verify(m, path, ids, views(rows), intern=True).reshape(-1, 2)
        j = 100
        with (RUNS / "completions.jsonl").open("w", encoding="utf8") as f:
            for r, v in zip(rows, scores, strict=True):
                if r["ok"] and agree(r["kind"], v):
                    row = {
                        "id": META[r["i"]]["id"],
                        "j": j,
                        "object": r["k"],
                        "kind": r["kind"],
                        "text": r["text"],
                    }
                    print(json.dumps(row, ensure_ascii=False), file=f)
                    j += 1
        print(j - 100, "statements retained")


if __name__ == "__main__":
    main()
