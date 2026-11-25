"""Build the offline Kaggle input from this checkout and the verified local CIFAR-10 files."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "kaggle/train_stage4.py", "scripts/__init__.py", "scripts/stage4.py", "scripts/stage4_report.py", "scripts/train.py",
    "src/__init__.py", "src/data.py", "src/splits.py", "src/resnet.py", "src/vit.py",
    "configs/data.json", "configs/stage4.json", "configs/resnet_pilot.json", "configs/vit_pilot.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/kaggle-input/stage4-kaggle-input.zip")
    args = parser.parse_args()
    data = json.loads((ROOT / "configs/data.json").read_bytes())
    indices = ROOT / data["indices_dir"]
    raw = ROOT / data["raw_dir"] / "cifar-10-batches-py"
    manifest = json.loads((indices / "manifest.json").read_bytes())
    files = [ROOT / name for name in SOURCES]
    files.extend([indices / "manifest.json", indices / "class_names.json"])
    files.extend(indices / entry["filename"] for entry in manifest["files"].values())
    files.extend(raw / name for name in ("batches.meta", "test_batch", *(f"data_batch_{i}" for i in range(1, 6))))
    for file in files:
        if not file.is_file():
            raise FileNotFoundError(file)

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=5) as bundle:
            for file in files:
                bundle.write(file, file.relative_to(ROOT))
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{output} ({output.stat().st_size / 2**20:.1f} MiB, {len(files)} files)")


if __name__ == "__main__":
    main()
