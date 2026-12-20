"""Быстрые локальные тесты: python -m unittest discover -v"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dataclasses import replace
from PIL import Image
from config import Config
from parameters import Parameters
from parts.data import prepare, read_rgb, split_rows
from parts.geometry import export_stl, voxelize
from parts.learning import Images, loader, iou, volume_loss
from parts.models import Classifier, PartUNet
from tests.fixtures import make_demo, photo, ring, step_ring


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_ring_and_axis_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            ring(path, "шайба", scale=(1, 0.75), height=0.5)
            vox, spans, warnings = voxelize(path / "STL" / "шайба.StL", 64)
            self.assertEqual(warnings, [])
            np.testing.assert_allclose(spans, [2, 1.5, 0.5])
            self.assertFalse(vox[:, 32, 32].any())  # сквозное отверстие
            self.assertTrue(vox[32, 32, 58])
            self.assertFalse(vox[32, 58, 32])
            self.assertFalse(vox[48, 32, 58])
            out = path / "model.stl"
            info = export_stl(vox, out, 0.5, size=40)
            self.assertEqual(info["problem_edges"], 0)
            self.assertGreater(info["triangles"], 0)
            v2, dims, _ = voxelize(out, 64)
            np.testing.assert_allclose(dims, [40, 30, 10], atol=1)
            np.testing.assert_array_equal(vox, v2)

    def test_no_fake_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.stl"
            with self.assertRaises(ValueError):
                export_stl(np.zeros((4, 4, 4)), path, 0.5)
            self.assertFalse(path.exists())

    def test_duplicate_groups(self):
        rows = [dict(image_sha=a, shape_sha=b) for a, b in
                [(0, 0), (1, 0), (1, 1), (2, 2), (3, 3)]]
        split_rows(rows, 4)
        self.assertEqual(len({r["split"] for r in rows[:3]}), 1)
        self.assertEqual({r["split"] for r in rows}, {"train", "val", "test"})
        split_rows(rows[:3], 4)
        self.assertTrue(all(r["split"] == "train" for r in rows[:3]))

    def test_dataset_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            work, data = Path(tmp) / "work", Path(tmp) / "data"
            p = Parameters(work=work, data=data, datasets=("Nuts", "Bolts"),
                           grid=32, model_format="stl", classifier_all_images=True)
            make_demo(data, p.datasets, 3)
            photo(data / "Nuts" / "unpaired.jpg")
            (data / "Nuts" / "broken.jpg").write_bytes(b"bad jpg")
            a = prepare(p)
            self.assertEqual(a, prepare(p))
            self.assertEqual(len(a["rows"]), 6)
            self.assertEqual(len(a["images"]), 7)
            self.assertEqual(len(json.loads((work / "issues.json").read_text("utf-8"))["issues"]), 2)
            with np.load(work / a["rows"][0]["cache"]) as cache:
                self.assertEqual(cache["vox"].shape, (32, 32, 32))
            self.assertEqual(np.load(work / a["images"][0]["image_cache"]).shape, (64, 64, 3))
            (work / "models").mkdir()
            (work / "models" / "classifier.pt").touch()
            with self.assertRaises(ValueError):
                prepare(replace(p, seed=p.seed + 1))
            self.assertEqual(a, json.loads((work / "manifest.json").read_text("utf-8")))

    def test_png_fallback_and_classifier_only(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            p = Parameters(work=root / "work", data=root, datasets=("A", "B"), grid=32,
                           device="cpu", classifier_all_images=True, workers=0)
            photo(root / "A" / "x.JpEg")
            photo(root / "A" / "ignored.PNG")
            photo(root / "B" / "z.PnG")
            transparent = root / "B" / "alpha.png"
            Image.new("RGBA", (40, 20), (255, 0, 0, 0)).save(transparent)
            self.assertTrue((read_rgb(transparent, 64) == 255).all())
            spec = prepare(p, images_only=True)
            self.assertEqual([r["name"] for r in spec["images"]], ["x.JpEg", "alpha.png", "z.PnG"])
            self.assertTrue(all("cache" not in r and "shape_sha" not in r for r in spec["images"]))
            self.assertEqual(len(spec["rows"]), 0)
            ds = Images(p.work, spec["images"])
            self.assertEqual(ds[2][1], 1)
            batches = loader(p, spec["images"], 2, classification=True, train=True, balanced=True)
            self.assertEqual(sorted(list(batches.sampler)), [0, 1, 2])

    def test_step_selection(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            p = Parameters(work=root / "work", data=root, datasets=("Part",), grid=32,
                           model_format="STP")
            ring(root / "Part", "item")
            step_ring(root / "Part" / "STEP" / "ITEM.step")
            step = prepare(p)
            self.assertEqual(step["rows"][0]["shape_name"], "ITEM.step")
            np.testing.assert_allclose(step["rows"][0]["extent_xyz"], [20, 20, 5], atol=0.1)
            with np.load(p.work / step["rows"][0]["cache"]) as cache:
                vox = cache["vox"]
                self.assertFalse(vox[:, 16, 16].any())
                self.assertTrue(vox[16, 16, 25])
            stl = prepare(replace(p, model_format="stl"))
            self.assertEqual(stl["rows"][0]["shape_name"], "item.StL")
            self.assertNotEqual(step["id"], stl["id"])
            self.assertEqual(step["image_id"], stl["image_id"])
            self.assertNotEqual(step["rows"][0]["cache"], stl["rows"][0]["cache"])

    def test_classifier_holdout(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            p = Parameters(work=root / "work", data=root, datasets=("New", "Nuts"),
                           grid=32, model_format="stl", classifier_all_images=False)
            make_demo(root, p.datasets, 4)
            photo(root / "New" / "unpaired.jpg")
            spec = prepare(p)
            train = {r["image_sha"] for r in spec["images"] if r["split"] == "train"}
            held = {r["image_sha"] for r in spec["rows"] if r["split"] != "train"}
            self.assertFalse(train & held)
            self.assertEqual(len(train), 5)
            self.assertEqual(len(held), 4)

    def test_configuration(self):
        for invalid in [(), ("Nuts", "nuts"), ("classifier",), ("../unsafe",)]:
            with self.assertRaises(ValueError):
                Parameters(datasets=invalid)
        for invalid in [{"activation": "invalid"}, {"unet_dropout": 1.2},
                        {"encoder_channels": (1, 2)}]:
            with self.assertRaises(ValueError):
                Config(**invalid)
        c = Config(classifier_dropout=0.37, unet_dropout=0.31, activation="gelu",
                   encoder_channels=(5, 8, 15, 20), decoder_channels=(16, 8, 7, 3))
        classifier = Classifier(2, c)
        self.assertEqual(classifier.head[-2].p, 0.37)
        self.assertIsInstance(classifier.head[-3], torch.nn.GELU)
        self.assertEqual(PartUNet(32, c).global_path[4].p, 0.31)

    def test_forward_backward(self):
        im = torch.randn(2, 3, 64, 64)
        self.assertEqual(tuple(Classifier(6, Config())(im).shape), (2, 6))
        model = PartUNet(32, Config())
        p = model(im)
        self.assertEqual(tuple(p.shape), (2, 1, 32, 32, 32))
        loss = volume_loss(p, torch.rand_like(p).round())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for param in model.parameters():
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())

    def test_iou(self):
        p = torch.tensor([[[0.8, 0.8, 0.1]], [[0.9, 0.1, 0.1]]])
        y = torch.tensor([[[1, 0, 1]], [[1, 0, 0]]])
        torch.testing.assert_close(iou(p, y, 0.5), torch.tensor([1/3, 1.]))


if __name__ == "__main__":
    unittest.main()
