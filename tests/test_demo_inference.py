"""Exercise the demo with synthetic images and tiny untrained model fixtures."""

import base64
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, features
import torch

from scripts.demo_inference import Predictor, _decode_image
from scripts.stage5 import load_model
from src.resnet import CifarResNet
from src.vit import VisionTransformer


def encode(image, fmt="PNG", **options):
    data = BytesIO()
    image.save(data, format=fmt, **options)
    return data.getvalue()


def save_fixture(folder, model_type, **args):
    folder.mkdir(parents=True)
    model = model_type(**args).eval()
    meta = {"model": model_type.__name__, "model_args": args, "class_names": [str(i) for i in range(10)]}
    config = {
        **meta, "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "training_config": {"fraction": 1.0, "data_seed": 0, "train_seed": 0},
        "index_files": {}, "data_config": {"normalization_mean": [0.1] * 3, "normalization_std": [0.25] * 3},
    }
    (folder / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "summary.json").write_text('{"best_epoch": 3, "best_val_accuracy": 0.2}', encoding="utf-8")
    torch.save({**meta, "epoch": 3, "val_accuracy": 0.2, "model_state_dict": model.state_dict()}, folder / "best.pt")
    return model


class DemoTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def test_discovery_and_scoring_match_saved_models(self):
        with torch.random.fork_rng(devices=[]):
            vit = save_fixture(self.root / "main/vit-p100-s0", VisionTransformer, depth=1, embed_dim=8, num_heads=2)
            with self.assertRaisesRegex(ValueError, "stage4-results.zip"):
                Predictor(self.root)
            resnet = save_fixture(self.root / "main/resnet-p100-s0", CifarResNet, depth=8, width=2)
            predictor = Predictor(self.root)
            self.assertEqual(predictor.pairs, [(100, 0)])
            raw = encode(Image.new("RGB", (45, 37), (255, 0, 0)))
            with self.assertRaisesRegex(ValueError, "seed"):
                predictor.predict(raw, 50, 2)
            with patch("scripts.demo_inference.load_model", wraps=load_model) as loader:
                result = predictor.predict(raw, 100, 0)
                self.assertEqual(result, predictor.predict(raw, 100, 0))
                self.assertEqual(loader.call_count, 2)
        json.dumps(result, allow_nan=False)
        with Image.open(BytesIO(base64.b64decode(result["image"].split(",")[1]))) as preview:
            self.assertEqual((preview.mode, preview.size), ("RGB", (32, 32)))
            self.assertEqual(preview.getpixel((0, 0)), (255, 0, 0))
        # Red after applying the fixture's saved mean and standard deviation.
        batch = torch.tensor([3.6, -0.4, -0.4]).reshape(1, 3, 1, 1).expand(1, 3, 32, 32)
        for name, model in (("vit", vit), ("resnet", resnet)):
            scores = result[name]
            with torch.inference_mode():
                expected = model(batch)[0].softmax(0)
            torch.testing.assert_close(torch.tensor(scores["probabilities"]), expected)
            self.assertEqual(scores["label"], result["classes"][expected.argmax().item()])
            self.assertEqual(scores["epoch"], 3)
        for kind in ("direct", "rollout"):
            weights = torch.tensor(result["attention"][kind])
            self.assertEqual(weights.shape, (8, 8))
            self.assertTrue((weights >= 0).all())
            self.assertAlmostEqual(weights.sum().item(), 1.0, places=5)

    def test_mismatched_class_order_is_rejected_before_loading(self):
        for model, name in (("vit", "VisionTransformer"), ("resnet", "CifarResNet")):
            folder = self.root / f"main/{model}-p100-s0"
            folder.mkdir(parents=True)
            config = {"model": name, "class_names": list("0123456789" if model == "vit" else "1023456789"),
                      "training_config": {"fraction": 1.0, "data_seed": 0, "train_seed": 0}}
            (folder / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
            (folder / "summary.json").touch()
            (folder / "best.pt").touch()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            Predictor(self.root).predict(encode(Image.new("L", (1, 1))), 100, 0)

    def test_unsupported_malformed_and_oversized_images(self):
        for raw in (b"not an image", encode(Image.new("RGB", (8, 8)), "BMP")):
            with self.assertRaisesRegex(ValueError, "PNG"):
                _decode_image(raw)
        with patch("scripts.demo_inference.Image.open") as opening:
            source = opening.return_value.__enter__.return_value
            source.width, source.height = 6000, 4001
            with self.assertRaisesRegex(ValueError, "24"):
                _decode_image(b"large")
            source.load.assert_not_called()

    def test_orientation_and_transparency(self):
        image = Image.new("L", (32, 32), 0)
        image.paste(255, (0, 0, 32, 16))
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise.
        result = _decode_image(encode(image, "JPEG", exif=exif))
        self.assertLess(result.getpixel((4, 16))[0], 10)
        self.assertGreater(result.getpixel((28, 16))[0], 245)
        self.assertNotIn("exif", result.info)
        for fmt in ("PNG", "WEBP") if features.check("webp") else ("PNG",):
            image = _decode_image(encode(Image.new("RGBA", (1, 1), (0, 0, 0, 0)), fmt))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
