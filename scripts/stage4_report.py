"""Evaluate frozen validation-selected checkpoints and export the stage 4 tables and curves."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
from statistics import mean, stdev

import torch
from torch import nn

from scripts.stage4 import digest, final_runs, read_json
from scripts.train import MODELS, run_epoch
from src.data import CifarDataModule, PROJECT_ROOT
from src.splits import subset_key


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def inspect_run(root, name, model, config, data):
    folder = root / name
    actual = read_json(folder / "run_config.json")
    summary = read_json(folder / "summary.json")
    rows = csv_rows(folder / "metrics.csv")
    key = subset_key(config["data_seed"], config["fraction"])
    index_records = {k: data.manifest["files"][k] for k in (key, "validation")}
    count = len(data.indices[key])
    steps_per_epoch = math.ceil(count / data.config["batch_size"])
    if (actual["training_config"] != config or actual["model"] != MODELS[model].__name__
            or actual["data_config"] != data.config or actual["index_files"] != index_records
            or actual["class_names"] != data.manifest["class_names"]):
        raise ValueError(f"{name} differs from the frozen configuration or saved splits")
    if len(rows) != config["epochs"] or summary["optimizer_steps"] != len(rows) * steps_per_epoch:
        raise ValueError(f"Incomplete epoch/step count in {name}")
    for i, row in enumerate(rows, start=1):
        if int(row["epoch"]) != i or int(row["optimizer_steps"]) != i * steps_per_epoch:
            raise ValueError(f"Inconsistent epoch log for {name}")
        if not all(math.isfinite(float(value)) for value in row.values()):
            raise ValueError(f"Non-finite metrics in {name}")
    best = max(rows, key=lambda row: float(row["val_accuracy"]))
    if (summary["best_epoch"] != int(best["epoch"]) or summary["best_val_accuracy"] != float(best["val_accuracy"])
            or not all((folder / f).is_file() for f in ("best.pt", "last.pt"))):
        raise ValueError(f"Best-checkpoint selection or files differ from the log for {name}")
    opt = actual["optimizer"].lower()
    record = {
        "run": name, "model": model, "train_percent": round(100 * config["fraction"]),
        "seed": config["train_seed"], "train_n": count, "validation_n": len(data.indices["validation"]),
        "trainable_parameters": actual["trainable_parameters"], "optimizer": actual["optimizer"],
        "lr": config[opt]["lr"], "weight_decay": config[opt]["weight_decay"],
        "epochs": len(rows), "optimizer_steps": summary["optimizer_steps"], "best_epoch": int(best["epoch"]),
        "validation_accuracy_pct": 100 * float(best["val_accuracy"]), "validation_loss": float(best["val_loss"]),
        "train_seconds": summary["train_seconds"], "validation_seconds": summary["validation_seconds"],
        "run_seconds": summary["run_seconds"], "train_indices_sha256": index_records[key]["sha256"],
        "validation_indices_sha256": index_records["validation"]["sha256"],
    }
    return record, rows


def evaluate_best(folder, record, data, loader, device, protocol_hash):
    checkpoint = folder / "best.pt"
    identity = {"checkpoint_sha256": digest(checkpoint), "protocol_sha256": protocol_hash,
                "split": "CIFAR-10 official test", "test_n": len(loader.dataset)}
    result_file = folder / "test_evaluation.json"
    if result_file.exists():
        saved = read_json(result_file)
        if any(saved[k] != v for k, v in identity.items()):
            raise ValueError(f"Saved test evaluation has a different checkpoint or protocol: {folder}")
        return saved

    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    actual = read_json(folder / "run_config.json")
    if (state["epoch"] != record["best_epoch"] or state["model_args"] != actual["model_args"]
            or state["model"] != actual["model"] or state["class_names"] != data.manifest["class_names"]
            or state["val_loss"] != record["validation_loss"]
            or 100 * state["val_accuracy"] != record["validation_accuracy_pct"]):
        raise ValueError(f"Checkpoint metadata mismatch at {folder}")
    model = MODELS[record["model"]](**state["model_args"]).to(device)
    model.load_state_dict(state["model_state_dict"])
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != record["trainable_parameters"]:
        raise ValueError(f"Parameter count mismatch at {folder}")
    loss, accuracy, _ = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    correct = round(accuracy * identity["test_n"])
    saved = {**identity, "test_correct": correct, "test_accuracy_pct": 100 * correct / identity["test_n"],
             "test_loss": loss, "evaluation_device": str(device), "evaluation_torch": str(torch.__version__)}
    temporary = result_file.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(result_file)
    return saved


def grouped_results(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["train_percent"], row["model"]), []).append(row)
    summaries = []
    for (percent, model), group in groups.items():
        scores = [row["test_accuracy_pct"] for row in group]
        summaries.append({
            "train_percent": percent, "model": model, "seeds": len(group),
            "test_accuracy_mean_pct": mean(scores), "test_accuracy_sd_pp": stdev(scores),
            "validation_accuracy_mean_pct": mean(row["validation_accuracy_pct"] for row in group),
            "trainable_parameters": group[0]["trainable_parameters"], "steps_per_run": group[0]["optimizer_steps"],
            "mean_train_seconds": mean(row["train_seconds"] for row in group),
            "mean_run_seconds": mean(row["run_seconds"] for row in group),
        })
    return summaries


def plot_curves(curves, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey="row")
    percentages = sorted({row["train_percent"] for row in curves})
    for column, percent in enumerate(percentages):
        axes[0, column].set_title(f"{percent}% dữ liệu train")
        for model, label, color in (("resnet", "ResNet-20", "#166887"), ("vit", "ViT", "#B44827")):
            group = [r for r in curves if r["train_percent"] == percent and r["model"] == model]
            epochs = sorted({int(r["epoch"]) for r in group})
            for axis, metric in zip(axes[:, column], ("accuracy", "loss")):
                for split, linestyle in (("train", "--"), ("val", "-")):
                    values = [[float(r[f"{split}_{metric}"]) for r in group if int(r["epoch"]) == epoch]
                              for epoch in epochs]
                    scale = 100 if metric == "accuracy" else 1
                    means = [scale * mean(v) for v in values]
                    axis.plot(epochs, means, color=color, linestyle=linestyle, linewidth=2,
                              label=f"{label} · {'validation' if split == 'val' else 'train'}")
                    if split == "val":
                        spread = [scale * stdev(v) for v in values]
                        axis.fill_between(epochs, [m-s for m, s in zip(means, spread)],
                                          [m+s for m, s in zip(means, spread)], color=color, alpha=0.14)
        for axis in axes[:, column]:
            axis.set_xticks(epochs)
            axis.grid(axis="y", alpha=0.25)
            axis.spines[["right", "top"]].set_visible(False)
        axes[1, column].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Top-1 accuracy (%)")
    axes[1, 0].set_ylabel("Cross-entropy loss")
    fig.suptitle("CIFAR-10 · Đường cong học theo lượng dữ liệu", fontsize=16, y=0.97)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 0.92), frameon=False)
    fig.text(0.5, 0.035, "Đường biểu diễn trung bình qua 3 seed. Dải màu là ±1 độ lệch chuẩn mẫu trên validation.",
             ha="center", fontsize=10)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.80, hspace=0.19, wspace=0.10)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "runs/stage4")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/stage4")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Inference device. Auto uses the training device when available, otherwise CPU.")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = args.output_dir.resolve()
    protocol = read_json(root / "protocol.json")
    if not (root / "frozen.json").is_file():
        parser.error("Tuning must finish and freeze both configurations before evaluation.")
    frozen = read_json(root / "frozen.json")
    protocol_hash = digest(root / "protocol.json")
    if frozen["protocol_sha256"] != protocol_hash:
        raise ValueError("Frozen models reference another protocol")
    if output.exists() and any(output.iterdir()):
        if not (output / "frozen.json").exists() or digest(output / "frozen.json") != digest(root / "frozen.json"):
            raise ValueError("Choose a new output directory for this experiment")
    planned = list(final_runs(protocol["design"], frozen["models"]))
    missing = [name for name, _, _ in planned if not (root / name / "summary.json").is_file()]
    if missing:
        parser.error(f"Training is incomplete. {len(missing)}/{len(planned)} final runs are pending, starting with {missing[0]}.")
    torch.set_num_threads(protocol["cpu_threads"])
    device_type = args.device
    if device_type == "auto":
        device_type = protocol["device"] if torch.cuda.is_available() else "cpu"
    if device_type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable for evaluation. Use --device cpu.")
    device = torch.device(device_type)
    data = CifarDataModule(root / "data_config.json")
    if (data.config != protocol["data"]
            or digest(PROJECT_ROOT / data.config["indices_dir"] / "manifest.json") != protocol["manifest_sha256"]):
        raise ValueError("Dataset or indices differ from the frozen protocol")
    runs, curves = [], []
    for name, model, config in planned:
        record, history = inspect_run(root, name, model, config, data)
        runs.append(record)
        if name.startswith("main/"):
            curves.extend({"model": model, "train_percent": record["train_percent"], "seed": record["seed"], **row}
                          for row in history)

    # Only open the official test set once every planned training run has passed inspection.
    test_loader = data.loader("test")
    if len(test_loader.dataset) != data.manifest["official_test_count"]:
        raise ValueError("Unexpected official test set size")
    for record in runs:
        score = evaluate_best(root / record["run"], record, data, test_loader, device, protocol_hash)
        record.update({k: score[k] for k in ("test_n", "test_correct", "test_accuracy_pct", "test_loss", "checkpoint_sha256")})
        print(f"{record['run']} | test {record['test_correct']}/{record['test_n']}", flush=True)

    main_rows = [r for r in runs if r["run"].startswith("main/")]
    ablations = []
    for off in (r for r in runs if r["run"].startswith("ablation/")):
        on = next(r for r in main_rows if (r["model"], r["train_percent"], r["seed"]) ==
                  ("vit", off["train_percent"], off["seed"]))
        ablations.append({
            "train_percent": off["train_percent"], "seed": off["seed"], "steps_per_run": off["optimizer_steps"],
            "on_run": on["run"], "off_run": off["run"], "on_parameters": on["trainable_parameters"],
            "off_parameters": off["trainable_parameters"], "on_best_epoch": on["best_epoch"], "off_best_epoch": off["best_epoch"],
            "on_validation_pct": on["validation_accuracy_pct"], "off_validation_pct": off["validation_accuracy_pct"],
            "on_test_pct": on["test_accuracy_pct"], "off_test_pct": off["test_accuracy_pct"],
            "on_minus_off_pp": on["test_accuracy_pct"] - off["test_accuracy_pct"],
        })
    output.mkdir(parents=True, exist_ok=True)
    for file in ("frozen.json", "protocol.json"):
        shutil.copyfile(root / file, output / file)
    save_csv(output / "tuning.csv", frozen["candidates"])
    save_csv(output / "main_runs.csv", main_rows)
    save_csv(output / "main_summary.csv", grouped_results(main_rows))
    save_csv(output / "ablation.csv", ablations)
    save_csv(output / "learning_curves.csv", curves)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "matplotlib-cache"))
    plot_curves(curves, output / "learning_curves.png")
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
