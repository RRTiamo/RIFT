"""The posting pipeline, training copies, and ten held-out repost conditions."""

import hashlib
import io

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

HELD = {"jpg": (30, 50), "webp": (60,)}


def _jpg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def _shift(im, fx=0.03):
    a = np.asarray(im)
    h, w = a.shape[:2]
    dx, dy = max(1, round(w * fx)), max(1, round(h * fx))
    return Image.fromarray(np.pad(a[dy:, dx:], ((0, dy), (0, dx), (0, 0)), mode="edge"))


def _crop(im, fr=0.05):
    w, h = im.size
    return im.crop((round(w * fr), round(h * fr), round(w * (1 - fr)), round(h * (1 - fr)))).resize(
        (w, h), Image.BICUBIC
    )


def _down(f):
    return lambda x: x.resize(
        (max(1, round(x.size[0] * f)), max(1, round(x.size[1] * f))), Image.LANCZOS
    ).resize(x.size, Image.BICUBIC)


def share(im):
    """Simulated posting of the query image (60 %, JPEG 75, back). Identical for edited and unedited queries."""
    w, h = im.size
    return _jpg(im.resize((round(w * 0.6), round(h * 0.6)), Image.LANCZOS), 75).resize(
        (w, h), Image.BICUBIC
    )


def change(im, u):
    """One random change; u: three numbers in [0, 1)."""
    kind = int(u[0] * 5)
    if kind == 0:
        return im
    if kind == 1:
        return _crop(im, 0.01 + 0.09 * u[1])
    if kind == 2:
        return _shift(im, 0.005 + 0.045 * u[1])
    if kind == 3:
        deg = (0.5 + 2.5 * u[1]) * (1 if u[2] < 0.5 else -1)
        return im.rotate(deg, resample=Image.BICUBIC, fillcolor=(0, 0, 0))
    return _down(0.4 + 0.5 * u[1])(im)


def make_share(share0, copy):
    def sh(im):
        q = share0(im)
        h = hashlib.md5(
            np.ascontiguousarray(np.asarray(q)[::7, ::7]).tobytes() + bytes([copy])
        ).digest()
        return change(q, np.frombuffer(h[:12], np.uint32) / 2**32)

    return sh


def _webp(im, q):
    b = io.BytesIO()
    im.save(b, "WEBP", quality=q)
    return Image.open(io.BytesIO(b.getvalue())).convert("RGB")


def _tone(im, a, b, c):
    for f, v in ((ImageEnhance.Brightness, a), (ImageEnhance.Contrast, b), (ImageEnhance.Color, c)):
        im = f(im).enhance(v)
    return im


def _mark(im, tag="@news_daily"):
    w, h = im.size
    s = max(12, round(h * 0.045))
    f = ImageFont.load_default(size=s)
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    tw = d.textlength(tag, font=f)
    x, y = w - tw - s * 0.6, h - s * 1.7
    d.text((x + 1, y + 1), tag, font=f, fill=(0, 0, 0, 130))
    d.text((x, y), tag, font=f, fill=(255, 255, 255, 190))
    return Image.alpha_composite(im.convert("RGBA"), lay).convert("RGB")


def _shot(im, top, bot, sc, dark, q):
    """A phone screenshot: the photo rescaled between two bars with a line of text, saved as JPEG."""
    w, h = round(im.size[0] * sc), round(im.size[1] * sc)
    bg, fg = ((18, 18, 18), (220, 220, 220)) if dark else ((255, 255, 255), (40, 40, 40))
    a, b = round(h * top), round(h * bot)
    c = Image.new("RGB", (w, h + a + b), bg)
    c.paste(im.resize((w, h), Image.BICUBIC), (0, a))
    ImageDraw.Draw(c).text(
        (8, max(2, a // 3)),
        "Breaking news   10:24",
        font=ImageFont.load_default(size=max(10, a // 3)),
        fill=fg,
    )
    return _jpg(c, q)


def _resize(im, side):
    s = side / max(im.size)
    return (
        im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
        if s < 1
        else im
    )


def chain(im):
    """2-4 random hops, drawn from the picture's own pixels (the same post always gets the same chain)."""
    h = hashlib.md5(np.ascontiguousarray(np.asarray(im)[::7, ::7]).tobytes() + b"chain").digest()
    r = np.random.default_rng(int.from_bytes(h[:8], "little"))
    for _ in range(int(r.integers(2, 5))):
        k = int(r.integers(0, 5))
        if k == 0:
            im = _jpg(_resize(im, int(r.integers(440, 721))), int(r.integers(45, 86)))
        elif k == 1:
            im = _webp(im, int(r.integers(45, 81)))
        elif k == 2:
            im = _shot(
                im,
                r.uniform(0.06, 0.15),
                r.uniform(0.06, 0.15),
                r.uniform(0.8, 1.2),
                r.random() < 0.5,
                int(r.integers(80, 93)),
            )
        elif k == 3:
            im = _mark(im, f"@user_{int(r.integers(1000, 9999))}")
        else:
            im = _tone(im, *r.uniform(0.9, 1.12, 3))
    return im


CONDS = {
    "clean": lambda x: x,
    "jpeg_q50": lambda x: _jpg(x, 50),
    "jpeg_q30": lambda x: _jpg(x, 30),
    "downscale_0.5": lambda x: x.resize(
        (max(1, x.width // 2), max(1, x.height // 2)), Image.LANCZOS
    ).resize(x.size, Image.BICUBIC),
    "crop_5pct": _crop,
    "shift_3pct": _shift,
    "webp_q60": lambda x: _webp(x, 60),
    "tone": lambda x: _tone(x, 1.08, 1.08, 1.1),
    "watermark": _mark,
    "screenshot": lambda x: _shot(x, 0.1, 0.1, 0.9, False, 85),
    "chain": chain,
}


CONDITIONS = tuple(c for c in CONDS if c != "clean")


def qual(r, lo, hi, held=()):
    q = int(r.integers(lo, hi))
    return q + 1 if q in held else q


def mark(im, r):
    w, h = im.size
    s = max(10, round(h * r.uniform(0.03, 0.08)))
    f, tag = (
        ImageFont.load_default(size=s),
        "".join(r.choice(list("abcdefghijkmnopqrstuvwxyz0123456789_@ "), int(r.integers(5, 16)))),
    )
    lay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    x, y = (
        r.uniform(0, max(1, w - 8 * s * 0.55)),
        r.choice([r.uniform(0, h * 0.12), r.uniform(h * 0.82, h - 1.3 * s), r.uniform(0, h - 1.3 * s)]),
    )
    c = 255 if r.random() < 0.8 else 0
    ImageDraw.Draw(lay).text((x, y), tag, font=f, fill=(c, c, c, int(r.integers(90, 230))))
    return Image.alpha_composite(im.convert("RGBA"), lay).convert("RGB")


def degrade(im, copy):
    """0-3 random repost steps, a function of the picture's own pixels; unedited and edited posts are treated alike."""
    h = hashlib.md5(
        np.ascontiguousarray(np.asarray(im)[::7, ::7]).tobytes() + b"deg" + bytes([copy])
    ).digest()
    r = np.random.default_rng(int.from_bytes(h[:8], "little"))
    for k in r.choice(6, int(r.choice([0, 1, 2, 3], p=[0.15, 0.4, 0.3, 0.15])), replace=False):
        if k == 0:
            im = _jpg(im, qual(r, 25, 91, HELD["jpg"]))
        elif k == 1:
            im = _webp(im, qual(r, 25, 86, HELD["webp"]))
        elif k == 2:
            im = _jpg(
                _resize(im, int(max(im.size) * r.uniform(0.4, 0.95))), qual(r, 40, 91, HELD["jpg"])
            )
        elif k == 3:
            im = _tone(im, *r.uniform(0.8, 1.25, 3))
        elif k == 4:
            im = mark(im, r)
        else:
            im = _shot(
                im,
                r.uniform(0.04, 0.16),
                r.uniform(0.04, 0.16),
                r.uniform(0.75, 1.25),
                r.random() < 0.5,
                qual(r, 70, 95),
            )
    return im


def steps():
    s = {"c0": share, "c1": make_share(share, 1), "c2": make_share(share, 2)}
    for c in (3, 4):
        s[f"c{c}"] = make_share(lambda im, c=c: degrade(share(im), c), c)
    for n in CONDITIONS:
        s[n] = lambda im, f=CONDS[n]: f(share(im))
    return s


def align(q, r, want_mask=False):
    """Register the posted image q onto the original r (similarity transform: scale, rotation, shift; SIFT + ratio
    test + RANSAC), so that a cropped, rescaled or shifted repost is compared with the right part of the original.
    Areas the post does not cover are filled from r (they then show no change). Transforms within half a pixel of the
    identity are skipped, so posts that are already aligned are passed through unchanged (no resampling).
    want_mask: also return the valid region (bool array of r's size: pixels the post covers), None when not warped.
    Reference-free models never see aligned posts."""
    import cv2

    a = cv2.cvtColor(np.asarray(r), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(np.asarray(q), cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=3000)
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    keep = (q, None) if want_mask else q
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return keep
    good = [
        m
        for m, n in (x for x in cv2.BFMatcher(cv2.NORM_L2).knnMatch(db, da, k=2) if len(x) == 2)
        if m.distance < 0.75 * n.distance
    ]
    if len(good) < 8:
        return keep
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    A, inl = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=3000, confidence=0.995
    )
    if A is None or inl is None or int(inl.sum()) < 8:
        return keep
    w, h = r.size
    corners = np.float32([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]])
    if (
        q.size == r.size and np.abs(corners @ A.T - corners[:, :2]).max() < 0.5
    ):  # another size: put it on r's canvas
        return keep
    warped = cv2.warpAffine(
        np.asarray(q), A, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT
    )
    valid = cv2.warpAffine(
        np.full((q.size[1], q.size[0]), 255, np.uint8), A, (w, h), flags=cv2.INTER_NEAREST
    )
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
    out = Image.fromarray(np.where(valid[..., None], warped, np.asarray(r)))
    return (out, valid) if want_mask else out


POST = steps()
