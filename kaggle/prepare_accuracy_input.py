"""Package source and existing data for Kaggle without importing or running PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/kaggle-input/accuracy-audit-input.zip")
    args = parser.parse_args()
    data = json.loads((ROOT / "configs/data.json").read_bytes())
    indices = ROOT / data["indices_dir"]
    manifest = json.loads((indices / "manifest.json").read_bytes())
    raw = ROOT / data["raw_dir"] / "cifar-10-batches-py"
    files = []
    for folder in ("src", "scripts", "kaggle", "tests"):
        files.extend((ROOT / folder).glob("*.py"))
    files.extend((ROOT / "configs").glob("*.json"))
    files.extend(ROOT / name for name in (
        "kaggle/accuracy_audit.ipynb", "reports/stage4-kaggle/frozen.json",
        "reports/stage4-kaggle/protocol.json", "reports/stage4-kaggle/main_runs.csv",
    ))
    files.extend([indices / "manifest.json", indices / "class_names.json"])
    files.extend(indices / item["filename"] for item in manifest["files"].values())
    files.extend(raw / name for name in ("batches.meta", "test_batch", *(f"data_batch_{i}" for i in range(1, 6))))
    files = sorted(set(files))
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    checksums = {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=5) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT))
            archive.writestr("input_checksums.json", json.dumps(checksums, indent=2) + "\n")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{output} ({output.stat().st_size / 2**20:.1f} MiB, {len(files)} files plus checksum manifest)")


if __name__ == "__main__":
    main()
