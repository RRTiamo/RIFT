import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from rift.complete import agree, unrelated
from rift.dataset import GRP, META, check, held, label, rows
from rift.edit import edit_head, pix
from rift.score import compose, metrics, predict
from rift.train import batches, objective
from rift.transforms import CONDITIONS, POST, align


class TestData(unittest.TestCase):
    def test_release(self):
        expected = check()
        folds = [rows(held(k)[1]) for k in range(5)]
        self.assertEqual([len(f) for f in folds], [1458, 1497, 1527, 1485, 1467])
        self.assertEqual(sorted(expected), sorted(r for f in folds for r in f))
        self.assertEqual(len(rows(held("fix")[1])), 1458)
        self.assertEqual(metrics(expected, np.array([label(*r) for r in expected]), 0)["F1"], 100.0)

    def test_pairing(self):
        self.assertEqual([label(0, p, 0) for p in range(3)], [0, 1, 2])
        self.assertEqual([label(0, p, 4) for p in range(3)], [0, 2, 1])
        self.assertEqual([label(0, p, 100) for p in range(3)], [0, 1, 1])
        other = list(unrelated([{"i": 0, "text": "demo"}]))
        self.assertEqual(len(other), 2)
        self.assertTrue(
            all(GRP[i] != GRP[0] and META[i]["lang"] == META[0]["lang"] for _, (i, _, _) in other)
        )
        self.assertTrue(agree("both", [0.51, 0.9]))
        self.assertFalse(agree("neither", [0.1, 0.5]))

    def test_prediction_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "pred").mkdir()
            for k in range(5):
                items = rows(held(k)[1])[::-1]
                i, p, j = np.array(items).T
                z = np.eye(3)[[label(*r) for r in items]]
                file = path / "pred" / f"w3_rift_f{k}_s0.npz"
                np.savez(file, i=i, p=p, j=j, z=z)
            samples, h = predict("rift", 0, "c0", "cv", "direct", folder=path)
            self.assertEqual(metrics(samples, h, 0)["F1"], 100.0)
            np.savez(file, i=i[1:], p=p[1:], j=j[1:], z=z[1:])
            with self.assertRaisesRegex(ValueError, "wrong-fold"):
                predict("rift", 0, "c0", "cv", "direct", folder=path)


class TestRift(unittest.TestCase):
    def test_compose(self):
        z = np.array([[0.0, 0.0, 100.0], [0.0, 4.0, 1.0], [10.0, 1.0, 4.0]])
        np.testing.assert_array_equal(compose(np.array([0.1, 0.9, 0.8]), z), [0, 1, 2])
        np.testing.assert_array_equal(
            compose(np.array([0.9, 0.9]), np.array([[9.0, 9.0], [-9.0, 9.0]])), [1, 2]
        )

    def test_training(self):
        tr, _ = held(0)
        for paired in (True, False):
            batch = batches(rows(tr), 0, 0, 1, paired)[0]
            z = torch.randn((2 * len(batch), 3) if paired else (2 * len(batch),), requires_grad=True)
            loss = objective(z, batch, paired)
            loss.backward()
            self.assertTrue(torch.isfinite(z.grad).all())

    def test_edit(self):
        im = Image.fromarray(np.random.default_rng(3).integers(0, 256, (90, 120, 3), dtype=np.uint8))
        self.assertEqual(len(CONDITIONS), 10)
        for c, f in POST.items():
            q = align(f(im), im).resize(im.size)
            feat = np.array(pix(im, q))
            self.assertTrue(np.isfinite(feat).all(), c)
            self.assertEqual(len(feat), 12)
        torch.set_num_threads(1)
        x = np.random.default_rng(0).normal(size=(6, 3, 12)).astype(np.float32)
        e = edit_head(np.arange(5), {"c0": x}, {"c0": x[5:]}, seeds=(0,))["c0"]
        self.assertEqual(e.shape, (1, 3))
        self.assertTrue(((e >= 0) & (e <= 1)).all())


if __name__ == "__main__":
    unittest.main()
