"""Preparation regression tests using fake images and a temporary project root.

No network access, real CIFAR files, or GPU is required. The fake training set
keeps CIFAR's true label counts while avoiding allocation of its image array.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "prepare_data.py"


class FakeCifar10:
    """Supply the dataset interface used by prepare_data, never image storage."""

    classes = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ]

    def __init__(self, train: bool):
        self.count = 50000 if train else 10000
        self.targets = np.repeat(np.arange(10, dtype=np.int64), self.count // 10)
        self.data = SimpleNamespace(shape=(self.count, 32, 32, 3))

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        label = int(self.targets[index])
        return Image.new("RGB", (32, 32), (label * 20, 80, 160)), label


class PrepareDataSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "_btl_prepare_data_safety_tests", SCRIPT_PATH
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load preparation script: {SCRIPT_PATH}")
        cls.prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.prepare)

    def setUp(self):
        # Keep all test writes in the authorized workspace. Some managed Windows
        # environments expose a TEMP directory without permission for children.
        self.temporary = tempfile.TemporaryDirectory(
            prefix="btl_split_test_", dir=Path(__file__).resolve().parent
        )
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = {
            "dataset": "CIFAR-10",
            "raw_dir": "data/raw",
            "indices_dir": "data/indices",
            "validation_per_class": 500,
            "split_seed": 42,
            "data_seeds": [0, 1, 2],
            "fractions": [0.1, 0.5, 1.0],
        }
        self.run_preparation(self.config)

    def run_preparation(self, config):
        def fake_dataset(raw_dir, *, train, download):
            self.assertEqual(Path(raw_dir), self.root / "data/raw")
            self.assertFalse(download, "Tests must never request a download")
            return FakeCifar10(train)

        with (
            patch.object(self.prepare, "PROJECT_ROOT", self.root),
            patch.object(self.prepare, "read_config", return_value=deepcopy(config)),
            patch.object(self.prepare, "CIFAR10", side_effect=fake_dataset),
            patch.object(sys, "argv", [str(SCRIPT_PATH)]),
            redirect_stdout(io.StringIO()),
        ):
            self.prepare.main()

    def snapshot_files(self):
        return {
            path.relative_to(self.root).as_posix(): path.read_bytes()
            for path in self.root.rglob("*")
            if path.is_file()
        }

    def test_changed_data_seeds_do_not_replace_existing_manifest_or_files(self):
        manifest_path = self.root / "data/indices/manifest.json"
        before_manifest = manifest_path.read_bytes()
        before_files = self.snapshot_files()
        manifest = json.loads(before_manifest)
        self.assertEqual(manifest["split_config"]["data_seeds"], [0, 1, 2])
        self.assertEqual(len(manifest["files"]), 11)

        # Removing seed 2 leaves every remaining .npy unchanged. Only a manifest
        # identity/config guard can prevent this previously silent replacement.
        changed_config = {**self.config, "data_seeds": [0, 1]}
        with patch.object(self.prepare.np, "save", wraps=np.save) as save:
            with self.assertRaisesRegex(ValueError, "new indices_dir"):
                self.run_preparation(changed_config)
            save.assert_not_called()

        self.assertEqual(manifest_path.read_bytes(), before_manifest)
        self.assertEqual(self.snapshot_files(), before_files)

    def test_manifest_uses_the_frozen_protocol_line_endings(self):
        manifest = (self.root / "data/indices/manifest.json").read_bytes()
        self.assertTrue(manifest.endswith(b"\r\n"))
        self.assertNotIn(b"\n", manifest.replace(b"\r\n", b""))

    def test_same_config_can_be_prepared_again_without_content_changes(self):
        before_files = self.snapshot_files()
        self.run_preparation(self.config)
        self.assertEqual(self.snapshot_files(), before_files)
        manifest = json.loads(
            (self.root / "data/indices/manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(manifest["fraction_denominator"], 45000)
        self.assertEqual(manifest["files"]["validation"]["count"], 5000)
        self.assertEqual(manifest["files"]["seed_0_p10"]["count"], 4500)


if __name__ == "__main__":
    unittest.main()
