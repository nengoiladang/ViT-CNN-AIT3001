"""Train phase 4 with Kaggle's CUDA environment and export the validation-selected checkpoints."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
RUN_FILES = ("run_config.json", "metrics.csv", "summary.json", "best.pt", "last.pt")


def pack_results(run_dir, output):
    from scripts.stage4 import digest, final_runs

    protocol = json.loads((run_dir / "protocol.json").read_bytes())
    frozen = json.loads((run_dir / "frozen.json").read_bytes())
    if frozen["protocol_sha256"] != digest(run_dir / "protocol.json"):
        raise ValueError("The frozen configuration belongs to a different protocol.")

    design = protocol["design"]
    run_names = [trial["run"] for trial in frozen["candidates"]]
    final = list(final_runs(design, frozen["models"]))
    run_names.extend(name for name, _, _ in final)
    shared = ["protocol.json", "data_config.json", "frozen.json"]
    files = [run_dir / name for name in shared]
    for name in run_names:
        files.extend(run_dir / name / file for file in RUN_FILES)
        with (run_dir / name / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            epochs = list(csv.DictReader(handle))
        config = json.loads((run_dir / name / "run_config.json").read_bytes())
        if len(epochs) != config["training_config"]["epochs"]:
            raise ValueError(f"Incomplete training log for {name}")
    for file in files:
        if not file.is_file() or file.stat().st_size == 0:
            raise FileNotFoundError(file)

    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=1) as bundle:
            for file in files:
                bundle.write(file, Path(run_dir.name) / file.relative_to(run_dir))
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {output} ({output.stat().st_size / 2**20:.1f} MiB, {len(run_names)} runs).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--check-only", action="store_true", help="Verify the packaged data and report the device, then exit.")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    import torch
    from src.data import CifarDataModule

    cuda = torch.cuda.is_available()
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | "
          f"device {torch.cuda.get_device_name(0) if cuda else 'CPU'}", flush=True)
    if not cuda and not args.check_only:
        parser.error("Enable a GPU in Kaggle Settings > Accelerator, then run the notebook again.")
    data = CifarDataModule()
    print(f"CIFAR-10 verified | training pool {len(data.indices['train_pool'])} | "
          f"validation {len(data.indices['validation'])} | {len(data.indices)} saved index arrays", flush=True)
    del data
    if args.check_only:
        return

    working = args.working_dir.resolve()
    working.mkdir(parents=True, exist_ok=True)
    run_dir = working / "stage4-kaggle"
    subprocess.run([
        sys.executable, "-B", "-u", "-m", "scripts.stage4", "--device", "cuda",
        "--cpu-threads", "4", "--run-dir", str(run_dir),
    ], cwd=ROOT, check=True)
    pack_results(run_dir, working / "stage4-results.zip")


if __name__ == "__main__":
    main()
