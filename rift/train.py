"""Train or resume a single fold and save held-out verifier logits."""

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import COPIES, RUNS, held, rows, truth
from .transforms import CONDITIONS
from .verifier import WORK, Coll, answer, load, loader

VARIANTS = ("rift", "nocomp", "perimg", "perimg_nocomp", "untuned", "noref", "rift_na")
ITEMS, LR = 8, 1e-4


def batches(pool, fold, seed, steps, paired):
    k = {"fix": 5, "en2zh": 6, "zh2en": 7}.get(fold, fold)
    rng = np.random.default_rng(1000 * seed + 100 * k + 7)
    order = np.concatenate(
        [rng.permutation(len(pool)) for _ in range(math.ceil(steps * ITEMS / len(pool)))]
    )[: steps * ITEMS]
    items = [
        (*pool[q], str(rng.choice(COPIES)), str(rng.choice(COPIES[1:])) if paired else None)
        for q in order
    ]
    return [items[q : q + ITEMS] for q in range(0, len(items), ITEMS)]


def objective(z, items, paired):
    target = torch.tensor(
        [truth(i, p, j) for i, p, j, *_ in items], device=z.device, dtype=torch.float32
    )
    edited = torch.tensor([p > 0 for _, p, *_ in items], device=z.device)
    changed = target[:, 0] != target[:, 1]
    if paired:
        labels = edited.long() * (1 + changed.long())
        return F.cross_entropy(z, labels.repeat_interleave(2))
    z = z.reshape(-1, 2)
    weights = torch.tensor(
        [
            [1.0, 1.0] if j >= 100 else [0.6 if v == (j in (0, 2)) else 3.0 for v in truth(i, p, j)]
            for i, p, j, *_ in items
        ],
        device=z.device,
    )
    loss = (weights * F.binary_cross_entropy_with_logits(z, target, reduction="none")).mean()
    if edited.any():
        a, b = z.unbind(1)
        flip = (torch.sigmoid(a) * torch.sigmoid(-b) + torch.sigmoid(-a) * torch.sigmoid(b)).clamp(
            1e-6, 1 - 1e-6
        )
        loss = (
            loss
            - torch.where(changed, flip.log(), (1 - flip).log())[edited].mean() * edited.float().mean()
        )
    return loss


def train(tr, args, kind, adapter):
    torch.manual_seed(args.seed)
    paired = kind != "per"
    steps = 6 if args.smoke else 1200
    pool = rows(tr, complete="nocomp" not in args.variant)
    items = batches(pool, args.fold, args.seed, steps, paired)
    model, path, ids = load("qwen2b", "direct" if paired else "noregion")
    co = Coll(path, kind)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.05)
    model.train()
    for s, (its, enc) in enumerate(zip(items, loader(items, co.batch, WORK), strict=True)):
        loss = objective(answer(model, enc, ids, paired), its, paired)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at step {s}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        if s % 50 == 0 or s == steps - 1:
            print(f"{s + 1}/{steps}: {loss.item():.4f}", flush=True)
    adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter))
    (adapter / "finished").write_text("1")
    return model, path, ids


@torch.inference_mode()
def evaluate(model, path, ids, te, args, kind, tag):
    model.eval()
    co = Coll(path, kind, unaligned=args.variant == "rift_na")
    samples = rows(te[:3] if args.smoke else te)
    i, p, j = np.array(samples).T
    out = RUNS / "pred"
    out.mkdir(parents=True, exist_ok=True)
    for c in ("c0",) + (CONDITIONS if args.reposts else ()):
        dest = out / (tag + ("" if c == "c0" else "@" + c) + ".npz")
        n = 32 if kind == "per" else 48
        chunks = [[(*row, c) for row in samples[q : q + n]] for q in range(0, len(samples), n)]
        z = (
            torch.cat(
                [answer(model, enc, ids, kind != "per").cpu() for enc in loader(chunks, co.batch, WORK)]
            )
            .double()
            .numpy()
        )
        np.savez(dest, i=i, p=p, j=j, z=z.reshape(len(samples), -1))
        print(dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("fold", choices=["0", "1", "2", "3", "4", "fix", "en2zh", "zh2en"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reposts", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.fold.isdigit():
        args.fold = int(args.fold)
    tr, te = held(args.fold)
    kind = (
        "per" if args.variant.startswith("perimg") else "noref" if args.variant == "noref" else "joint"
    )
    tag = ("smoke_" if args.smoke else "") + f"w3_{args.variant}_f{args.fold}_s{args.seed}"
    adapter = RUNS / "adp" / tag.replace("rift_na", "rift")
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen training and inference require CUDA.")
    if args.variant == "untuned":
        model, path, ids = load("qwen2b", "direct", train=False)
    elif (adapter / "finished").exists() and (not args.smoke or args.variant == "rift_na"):
        model, path, ids = load(
            "qwen2b", "noregion" if kind == "per" else "direct", adapter=str(adapter), train=False
        )
    elif args.variant == "rift_na":
        raise FileNotFoundError(f"Train rift first: {adapter}")
    else:
        model, path, ids = train(tr, args, kind, adapter)
    evaluate(model, path, ids, te, args, kind, tag)


if __name__ == "__main__":
    main()
