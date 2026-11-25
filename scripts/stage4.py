"""Run equal-budget tuning, freeze both configurations, then train main and ablation runs."""

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from src.data import PROJECT_ROOT
import torch


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path, content):
    """Preserve the design and selections across restarts."""
    if path.exists():
        if read_json(path) != content:
            raise ValueError(f"{path} differs from the requested experiment. Choose another run directory.")
        return
    with path.open("x", encoding="utf-8") as handle:
        json.dump(content, handle, indent=2, allow_nan=False)
        handle.write("\n")


def training_run(root, name, model, config, device, threads):
    destination = root / name
    if destination.exists():
        previous = read_json(destination / "run_config.json")
        if previous["training_config"] != config or previous["model"] != {"resnet": "CifarResNet", "vit": "VisionTransformer"}[model]:
            raise ValueError(f"Configuration mismatch at {destination}")
        for filename in ("metrics.csv", "best.pt", "last.pt", "summary.json"):
            if not (destination / filename).is_file():
                raise FileNotFoundError(destination / filename)
        print(f"Already completed {name}", flush=True)
        return
    print(f"Training {name}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Only a complete run appears at its final location. A restart retries interrupted runs.
    with TemporaryDirectory(dir=root, prefix="training-") as temporary:
        working = Path(temporary)
        config_path = working / "config.json"
        write_once(config_path, config)
        subprocess.run([
            sys.executable, "-B", "-u", "-m", "scripts.train", "--model", model,
            "--config", str(config_path), "--data-config", str(root / "data_config.json"),
            "--device", device, "--cpu-threads", str(threads), "--run-dir", str(working / "run"),
        ], cwd=PROJECT_ROOT, check=True)
        (working / "run").rename(destination)


def tune(root, protocol):
    tuning = protocol["design"]["tuning"]
    candidates, models = [], {}
    for model, grid in tuning["grid"].items():
        trials = []
        opt = grid["optimizer"]
        for index, (lr, decay) in enumerate(product(grid["lr"], grid["weight_decay"]), start=1):
            config = deepcopy(protocol["base"][model])
            config.update({k: tuning[k] for k in ("fraction", "data_seed", "train_seed", "epochs")})
            config[opt].update(lr=lr, weight_decay=decay)
            name = f"tuning/{model}-{index}"
            training_run(root, name, model, config, protocol["device"], protocol["cpu_threads"])
            summary = read_json(root / name / "summary.json")
            with (root / name / "metrics.csv").open(newline="", encoding="utf-8") as handle:
                best = next(row for row in csv.DictReader(handle) if int(row["epoch"]) == summary["best_epoch"])
            record = {
                "run": name, "model": model, "grid_order": index, "lr": lr, "weight_decay": decay,
                "best_epoch": summary["best_epoch"], "val_accuracy": float(best["val_accuracy"]),
                "val_loss": float(best["val_loss"]), "optimizer_steps": summary["optimizer_steps"],
            }
            trials.append(record)
            candidates.append(record)
        winner = min(trials, key=lambda r: (-r["val_accuracy"], r["val_loss"], r["grid_order"]))
        winning_config = read_json(root / winner["run"] / "run_config.json")["training_config"]
        models[model] = {"model": winning_config["model"], opt: winning_config[opt]}
        print(f"Selected {winner['run']} on validation: {winner['val_accuracy']:.2%}", flush=True)
    return {"protocol_sha256": digest(root / "protocol.json"), "models": models, "candidates": candidates}


def final_runs(design, models):
    main = design["main"]
    for fraction, seed, model in product(main["fractions"], main["seeds"], models):
        config = dict(models[model], fraction=fraction, data_seed=seed, train_seed=seed, epochs=main["epochs"])
        yield f"main/{model}-p{round(100 * fraction)}-s{seed}", model, config
    ablation = design["ablation"]
    seed = ablation["seed"]
    for fraction in ablation["fractions"]:
        config = deepcopy(models["vit"])
        config["model"]["use_positional_embedding"] = False
        config.update(fraction=fraction, data_seed=seed, train_seed=seed, epochs=main["epochs"])
        yield f"ablation/vit-no-pos-p{round(100 * fraction)}-s{seed}", "vit", config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "runs/stage4")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1 or (args.device == "cuda" and not torch.cuda.is_available()):
        parser.error("Invalid CPU thread count or unavailable CUDA device")
    root = args.run_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    configs = PROJECT_ROOT / "configs"
    data = read_json(configs / "data.json")
    protocol = {
        "design": read_json(configs / "stage4.json"), "data": data,
        "base": {model: read_json(configs / f"{model}_pilot.json") for model in ("resnet", "vit")},
        "manifest_sha256": digest(PROJECT_ROOT / data["indices_dir"] / "manifest.json"),
        "source_sha256": {name: digest(PROJECT_ROOT / name) for name in (
            "src/data.py", "src/splits.py", "src/resnet.py", "src/vit.py", "scripts/train.py", "scripts/stage4.py",
        )},
        "device": args.device, "cpu_threads": args.cpu_threads, "torch": str(torch.__version__),
    }
    write_once(root / "protocol.json", protocol)
    write_once(root / "data_config.json", data)
    selected = tune(root, protocol)
    lock = root / "frozen.json"
    selected["frozen_utc"] = read_json(lock)["frozen_utc"] if lock.exists() else datetime.now(timezone.utc).isoformat()
    write_once(lock, selected)
    for name, model, config in final_runs(protocol["design"], selected["models"]):
        training_run(root, name, model, config, args.device, args.cpu_threads)
    print("Training complete. All main and ablation checkpoints are ready for held-out evaluation.", flush=True)


if __name__ == "__main__":
    main()
