"""Download verified CIFAR-10 and persist reproducible index lists."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from torchvision.datasets import CIFAR10
from PIL import Image, ImageDraw, ImageFont

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import PROJECT_ROOT, read_config
from src.splits import make_splits, stable_index_hash, validate_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--download", action="store_true", help="Allow download from the official dataset source")
    args = parser.parse_args()
    cfg = read_config(args.config)
    raw_dir = PROJECT_ROOT / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    train = CIFAR10(raw_dir, train=True, download=args.download)
    test = CIFAR10(raw_dir, train=False, download=args.download)
    if len(train) != 50000 or len(test) != 10000 or train.data.shape != (50000, 32, 32, 3):
        raise ValueError("Unexpected CIFAR-10 dimensions/counts")
    split = make_splits(train.targets, cfg["validation_per_class"], cfg["split_seed"], cfg["data_seeds"], cfg["fractions"])
    summary = validate_splits(train.targets, split)
    folder = PROJECT_ROOT / cfg["indices_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {"train_pool": split["train_pool"], "validation": split["validation"], **split["subsets"]}
    existing_manifest = folder / "manifest.json"
    if existing_manifest.exists():
        previous = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if (previous.get("schema_version") != 1 or previous.get("dataset") != "CIFAR-10"
                or previous.get("split_config") != split["config"]
                or previous.get("class_names") != train.classes
                or previous.get("original_train_count") != len(train)
                or previous.get("official_test_count") != len(test)
                or previous.get("index_namespace") != summary["index_namespace"]):
            raise ValueError("Existing manifest has a different split config or dataset identity. Use a new indices_dir.")
    # Fail before any writes if an existing index file has different contents.
    for name, indices in arrays.items():
        path = folder / f"{name}.npy"
        if path.exists() and stable_index_hash(np.load(path, allow_pickle=False)) != stable_index_hash(indices):
            raise ValueError(f"Refusing to replace a different split: {path}. Use a new indices_dir.")
    files = {}
    for name, indices in arrays.items():
        path = folder / f"{name}.npy"
        np.save(path, indices, allow_pickle=False)
        files[name] = {"filename": path.name, **summary["splits"][name]}
    manifest = {"schema_version": 1, "dataset": "CIFAR-10", "source_url": "https://cave.cs.toronto.edu/kriz/cifar.html",
                "archive_md5": "c58f30108f718f92721af3b95e74349a", "class_names": train.classes,
                "original_train_count": len(train), "official_test_count": len(test),
                "test_index_namespace": "test:00000 through test:09999 (official test split, kept separate)",
                "split_config": split["config"], "fraction_denominator": len(split["train_pool"]),
                "index_namespace": summary["index_namespace"], "files": files,
                "numpy_version": np.__version__, "rng": "numpy.random.default_rng / PCG64"}
    # The published checkpoint protocol hashes the original CRLF manifest byte for byte.
    existing_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\r\n"
    )
    (folder / "class_names.json").write_text(json.dumps(train.classes, indent=2) + "\n", encoding="utf-8")
    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "split_validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (reports / "split_counts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "total", *train.classes, "sha256"])
        for name, record in summary["splits"].items():
            writer.writerow([name, record["count"], *record["per_class"].values(), record["sha256"]])
    canvas = Image.new("RGB", (1000, 460), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    labels = np.asarray(train.targets)
    for cls, label in enumerate(train.classes):
        picks = split["validation"][labels[split["validation"]] == cls][:4]
        for row, index in enumerate(picks):
            x, y = cls * 100, row * 115
            canvas.paste(train[int(index)][0].resize((88, 88), Image.Resampling.NEAREST), (x + 6, y + 2))
            draw.text((x + 3, y + 91), label, font=font, fill="black")
    canvas.save(reports / "cifar10_validation_samples.png")
    print(json.dumps({"prepared": True, "train_pool": len(split["train_pool"]), "validation": len(split["validation"]),
                      "test": len(test), "subsets": {k: len(v) for k, v in split["subsets"].items()}}, indent=2))


if __name__ == "__main__":
    main()
