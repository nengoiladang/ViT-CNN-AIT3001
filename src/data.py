"""One image pipeline and one index manifest for both CNN and ViT."""
from __future__ import annotations

from functools import cached_property
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from .splits import stable_index_hash, subset_key, validate_splits

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_config(path=None):
    path = PROJECT_ROOT / "configs/data.json" if path is None else Path(path).resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def collate_images(samples):
    return {"images": torch.stack([s[0] for s in samples]),
            "labels": torch.tensor([s[1] for s in samples], dtype=torch.long),
            "image_ids": [s[2] for s in samples]}


class IndexedImages(Dataset):
    def __init__(self, raw, indices, transform, namespace):
        self.raw, self.indices, self.transform, self.namespace = raw, indices, transform, namespace

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, offset):
        index = int(self.indices[offset])
        image, label = self.raw[index]
        return self.transform(image), label, f"{self.namespace}:{index:05d}"


class CifarDataModule:
    def __init__(self, config_path=None):
        self.config = read_config(config_path)
        cfg = self.config
        self.train_raw = datasets.CIFAR10(PROJECT_ROOT / cfg["raw_dir"], train=True, download=False)
        folder = PROJECT_ROOT / cfg["indices_dir"]
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        expected_config = {"val_per_class": cfg["validation_per_class"], "split_seed": cfg["split_seed"],
                           "data_seeds": cfg["data_seeds"], "fractions": sorted(cfg["fractions"])}
        if self.manifest["split_config"] != expected_config:
            raise ValueError("Config differs from saved manifest. Regenerate into a new indices_dir.")
        self.indices = {}
        for name, record in self.manifest["files"].items():
            arr = np.load(folder / record["filename"], allow_pickle=False)
            if stable_index_hash(arr) != record["sha256"]:
                raise ValueError(f"Index checksum mismatch: {name}")
            self.indices[name] = arr
        validate_splits(self.train_raw.targets, {
            "train_pool": self.indices["train_pool"], "validation": self.indices["validation"],
            "subsets": {k: v for k, v in self.indices.items() if k.startswith("seed_")},
            "config": expected_config,
        })
        if self.train_raw.classes != self.manifest["class_names"]:
            raise ValueError("Class mapping differs from manifest")
        normal = [transforms.ToTensor(), transforms.Normalize(cfg["normalization_mean"], cfg["normalization_std"])]
        self.eval_transform = transforms.Compose(normal)
        self.train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=cfg["crop_padding"]),
            transforms.RandomHorizontalFlip(cfg["horizontal_flip_probability"]), *normal])

    @cached_property
    def test_raw(self):
        return datasets.CIFAR10(PROJECT_ROOT / self.config["raw_dir"], train=False, download=False)

    def dataset(self, split, fraction=1.0, data_seed=0):
        if split == "train":
            key = subset_key(data_seed, fraction)
            if key not in self.indices:
                raise ValueError(f"No saved subset {key}")
            return IndexedImages(self.train_raw, self.indices[key], self.train_transform, "train")
        if split == "validation":
            return IndexedImages(self.train_raw, self.indices["validation"], self.eval_transform, "train")
        if split == "test":
            return IndexedImages(self.test_raw, np.arange(len(self.test_raw)), self.eval_transform, "test")
        raise ValueError("split must be train, validation, or test")

    def loader(self, split, fraction=1.0, data_seed=0, train_seed=0, batch_size=None, num_workers=None):
        return DataLoader(self.dataset(split, fraction, data_seed),
            batch_size=batch_size or self.config["batch_size"], shuffle=split == "train",
            num_workers=self.config["num_workers"] if num_workers is None else num_workers,
            generator=torch.Generator().manual_seed(train_seed), worker_init_fn=seed_worker,
            collate_fn=collate_images, drop_last=False, pin_memory=torch.cuda.is_available())
