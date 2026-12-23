"""Qwen verifier and input templates used by the third manuscript."""

import os

import torch
from PIL import Image

from .dataset import ROOT, image_file, statement
from .edit import posted

SIDE = 448
WORK = int(os.getenv("WORK", "6"))
MODELS = {"qwen2b": "qwen2b", "qwen8b": "qwen3vl8b", "intern8b": "internvl35_8b"}
ZS_FAIR = (
    "Image 1 is the original news photo. Image 2 is the photo as it was reposted on social media; reposting "
    'resizes and recompresses photos, which does not count as editing. Statement: "{t}"\n'
    "Compare the two images and choose one: A) Image 2 has the same content as Image 1 (no edit apart from "
    "resizing or compression); B) Image 2 was edited, but the edit does not concern what the statement "
    "describes; C) Image 2 was edited in what the statement describes, so the statement's fact differs "
    "between the two images. Answer with only the letter."
)
PROMPT = (
    "The image is a news photo as it was reposted on social media; reposting resizes and recompresses photos, which does not count as "
    'editing. The original photo is not available. Statement: "{t}"\nChoose one: A) The photo has not been edited (apart from resizing or '
    "compression); B) The photo was edited, but the edit does not concern what the statement describes; C) The photo was edited in what the "
    "statement describes, so the statement's fact differs from the original photo. Answer with only the letter."
)
ASK = 'Look at the news photo. Statement: "{t}"\nIs the statement true for this photo? Answer with only yes or no.'


def answer_ids(tok, words):
    return sorted(
        {
            tok.encode(x, add_special_tokens=False)[0]
            for w in words
            for x in (w, w.capitalize(), " " + w, " " + w.capitalize())
        }
    )


def load(key, variant, adapter=None, train=True):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = str(ROOT / "models" / MODELS[key])
    tok = AutoProcessor.from_pretrained(path).tokenizer
    if variant == "direct":
        ids = [[tok.convert_tokens_to_ids(c)] for c in "ABC"]
    else:
        ids = [answer_ids(tok, ["yes"]), answer_ids(tok, ["no"])]
        assert not set(ids[0]) & set(ids[1])
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda")
    if variant != "frozen":
        from peft import LoraConfig, PeftModel, get_peft_model

        model = (
            PeftModel.from_pretrained(model, adapter)
            if adapter
            else get_peft_model(
                model,
                LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    bias="none",
                    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
                ),
            )
        )
    if train:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model, path, ids


def answer(model, enc, ids, direct):
    """-> z = log-odds of yes (or the three letters' logits)."""
    enc = {k: v.cuda(non_blocking=True) for k, v in enc.items()}
    enc = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in enc.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lo = model(**enc, logits_to_keep=1).logits[:, -1].float()
    if direct:
        return lo[:, [i[0] for i in ids]]
    return torch.logsumexp(lo[:, ids[0]], -1) - torch.logsumexp(lo[:, ids[1]], -1)


def loader(items, coll, workers):
    return torch.utils.data.DataLoader(
        items,
        batch_size=None,
        collate_fn=coll,
        num_workers=workers,
        prefetch_factor=4 if workers else None,
        pin_memory=True,
    )


def picture(i, p, c, unaligned=False):
    file = image_file(i, 0) if p < 0 else posted(i, p, c, unaligned)
    im = Image.open(file).convert("RGB")
    scale = SIDE / max(im.size)
    return im.resize([max(32, round(x * scale)) for x in im.size], Image.BICUBIC) if scale < 1 else im


class Coll:
    def __init__(self, path, kind="joint", unaligned=False):
        self.path = path
        self.kind = kind
        self.unaligned = unaligned
        self.proc = None

    def enc(self, cells):
        if self.proc is None:
            from transformers import AutoProcessor

            self.proc = AutoProcessor.from_pretrained(self.path)
            self.proc.tokenizer.padding_side = "left"
        pt = [
            self.proc.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [{"type": "image"}] * len(I) + [{"type": "text", "text": q}],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for I, q in cells
        ]
        return dict(
            self.proc(
                text=pt, images=[x for I, _ in cells for x in I], padding=True, return_tensors="pt"
            )
        )

    def cells(self, i, p, j, c, c2=None):
        t = statement(i, j)
        if self.kind == "per":
            return [([picture(i, s, c)], ASK.format(t=t)) for s in (-1, p)]
        copies = [c, c2] if c2 else [c]
        if self.kind == "noref":
            from .transforms import POST

            out = []
            for d in copies:
                x = POST[d](Image.open(image_file(i, p)).convert("RGB"))
                scale = SIDE / max(x.size)
                if scale < 1:
                    x = x.resize([max(32, round(v * scale)) for v in x.size], Image.BICUBIC)
                out.append(([x], PROMPT.format(t=t)))
            return out
        r = picture(i, -1, c)
        return [([r, picture(i, p, d, self.unaligned)], ZS_FAIR.format(t=t)) for d in copies]

    def batch(self, items):
        return self.enc([cell for it in items for cell in self.cells(*it)])
