"""Train a CIFAR-10 model and record train/validation metrics."""

import argparse
import csv
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from PIL import __version__ as pillow_version
import torch
from torch import nn
import torchvision

from src.data import CifarDataModule, PROJECT_ROOT, seed_everything
from src.resnet import CifarResNet
from src.splits import subset_key
from src.vit import VisionTransformer


MODELS = {"resnet": CifarResNet, "vit": VisionTransformer}
OPTIMIZERS = {"sgd": torch.optim.SGD, "adamw": torch.optim.AdamW}


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    start = perf_counter()
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.long, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = labels.size(0)
            loss_sum += loss.detach() * batch_size
            correct += logits.detach().argmax(dim=1).eq(labels).sum()
            count += batch_size

    mean_loss = loss_sum.item() / count
    accuracy = correct.item() / count
    if not math.isfinite(mean_loss):
        raise RuntimeError("Non-finite loss. Check the learning rate and input data.")
    return mean_loss, accuracy, perf_counter() - start


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path, state):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main(fixed_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if fixed_model is None:
        parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--config", type=Path, help="Training configuration (defaults to the selected model's pilot)")
    parser.add_argument("--data-config", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True, help="New folder for logs and checkpoints")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4, help="PyTorch threads when training on CPU")
    args = parser.parse_args()

    model_name = fixed_model or args.model
    model_type = MODELS[model_name]
    config_path = args.config or PROJECT_ROOT / f"configs/{model_name}_pilot.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    optimizer_keys = OPTIMIZERS.keys() & config.keys()
    if len(optimizer_keys) != 1:
        parser.error("Training configuration must provide exactly one optimizer: sgd or adamw")
    optimizer_key = next(iter(optimizer_keys))
    optimizer_type = OPTIMIZERS[optimizer_key]
    if type(config["epochs"]) is not int or config["epochs"] < 1:
        parser.error("epochs must be a positive integer")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.run_dir.exists():
        parser.error("--run-dir already exists. Choose a new folder.")

    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("CUDA is unavailable in this PyTorch environment. Select --device cpu or auto.")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and cuda_available) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    seed_everything(config["train_seed"])
    data = CifarDataModule(args.data_config)
    train_loader = data.loader(
        "train", fraction=config["fraction"], data_seed=config["data_seed"], train_seed=config["train_seed"]
    )
    validation_loader = data.loader("validation", train_seed=config["train_seed"])
    labels = data.manifest["class_names"]
    model_args = {**config["model"], "num_classes": len(labels)}
    model = model_type(**model_args).to(device)
    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = optimizer_type(model.parameters(), **config[optimizer_key])
    criterion = nn.CrossEntropyLoss()
    train_key = subset_key(config["data_seed"], config["fraction"])

    args.run_dir.mkdir(parents=True)
    write_json(args.run_dir / "run_config.json", {
        "model": model_type.__name__,
        "model_args": model_args,
        "optimizer": optimizer_type.__name__,
        "trainable_parameters": parameter_count,
        "class_names": labels,
        "training_config": config,
        "data_config": data.config,
        "index_files": {key: data.manifest["files"][key] for key in (train_key, "validation")},
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pillow": pillow_version,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
            "cuda_available": cuda_available,
            "cpu_threads": torch.get_num_threads(),
        },
    })
    print(
        f"model={model_name} | device={device} | trainable_parameters={parameter_count:,} | "
        f"train={len(train_loader.dataset):,} | validation={len(validation_loader.dataset):,}",
        flush=True,
    )

    start = perf_counter()
    best_accuracy = -1.0
    best_epoch = 0
    steps = 0
    total_train_seconds = total_validation_seconds = 0.0
    with (args.run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        log = csv.writer(handle)
        log.writerow([
            "epoch", "optimizer_steps", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
            "train_seconds", "val_seconds",
        ])
        for epoch in range(1, config["epochs"] + 1):
            train_loss, train_accuracy, train_seconds = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_accuracy, val_seconds = run_epoch(model, validation_loader, criterion, device)
            steps += len(train_loader)
            total_train_seconds += train_seconds
            total_validation_seconds += val_seconds
            state = {
                "epoch": epoch,
                "optimizer_steps": steps,
                "model": model_type.__name__,
                "model_args": model_args,
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer_type.__name__,
                "optimizer_state_dict": optimizer.state_dict(),
                "class_names": labels,
                "val_accuracy": val_accuracy,
                "val_loss": val_loss,
            }
            save_checkpoint(args.run_dir / "last.pt", state)
            if val_accuracy > best_accuracy:
                save_checkpoint(args.run_dir / "best.pt", state)
                best_epoch, best_accuracy = epoch, val_accuracy

            log.writerow([epoch, steps, train_loss, train_accuracy, val_loss, val_accuracy, train_seconds, val_seconds])
            handle.flush()
            print(
                f"epoch {epoch}/{config['epochs']} | steps={steps} | "
                f"train loss={train_loss:.4f}, acc={train_accuracy:.2%} ({train_seconds:.1f}s) | "
                f"val loss={val_loss:.4f}, acc={val_accuracy:.2%} ({val_seconds:.1f}s)",
                flush=True,
            )

    write_json(args.run_dir / "summary.json", {
        "best_epoch": best_epoch,
        "best_val_accuracy": best_accuracy,
        "optimizer_steps": steps,
        "train_seconds": total_train_seconds,
        "validation_seconds": total_validation_seconds,
        "run_seconds": perf_counter() - start,
    })
    print(f"Best validation accuracy: {best_accuracy:.2%} at epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
