"""Run duration controls on Kaggle GPU, using the unchanged stage 4 trainer."""

import argparse
from copy import deepcopy
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import mean, stdev
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_plan(models, epochs, fractions, seeds):
    if type(epochs) is not int or epochs < 6:
        raise ValueError("Use at least 6 epochs to retain the six-epoch control.")
    if not fractions or len(set(fractions)) != len(fractions) or any(f not in (0.1, 0.5, 1.0) for f in fractions):
        raise ValueError("Fractions must be unique values from 0.1, 0.5, 1.0.")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s not in (0, 1, 2) for s in seeds):
        raise ValueError("Seeds must be unique values from the saved seeds 0, 1, 2.")
    if set(models) != {"resnet", "vit"}:
        raise ValueError("Both frozen architectures are required.")
    planned = []
    for fraction in fractions:
        for seed in seeds:
            for model in ("resnet", "vit"):
                config = deepcopy(models[model])
                config.update(fraction=fraction, data_seed=seed, train_seed=seed, epochs=epochs)
                planned.append((f"{model}-p{round(100 * fraction)}-s{seed}", model, config))
    return planned


def summarize_prefixes(history, milestones):
    if [int(row["epoch"]) for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Epoch history must be complete and ordered.")
    result = []
    for horizon in sorted(set(milestones)):
        if not 1 <= horizon <= len(history):
            raise ValueError("Requested milestone is outside the completed history.")
        best = max(history[:horizon], key=lambda row: float(row["val_accuracy"]))
        last = history[horizon - 1]
        result.append({
            "epochs_available": horizon,
            "best_epoch": int(best["epoch"]),
            "best_validation_pct": 100 * float(best["val_accuracy"]),
            "validation_loss_at_best": float(best["val_loss"]),
            "last_validation_pct": 100 * float(last["val_accuracy"]),
            "last_train_online_pct": 100 * float(last["train_accuracy"]),
            "optimizer_steps": int(last["optimizer_steps"]),
        })
    return result


def pack_results(run_dir, output):
    files = [path for path in sorted(run_dir.rglob("*"))
             if path.is_file() and path.suffix in (".json", ".csv", ".pt", ".png")
             and not any(part.startswith("training-") or part == "matplotlib-cache"
                         for part in path.relative_to(run_dir).parts)]
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            for path in files:
                archive.write(path, Path(run_dir.name) / path.relative_to(run_dir))
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    print(f"Saved {output} ({output.stat().st_size / 2**20:.1f} MiB)", flush=True)


def export_report(run_dir, planned, data, design, epochs):
    from scripts.stage4_report import inspect_run, save_csv

    milestones = sorted({6, epochs, *(e for e in design["milestones"] if e <= epochs)})
    historical = {(r["model"], int(r["train_percent"]), int(r["seed"])): r
                  for r in read_csv(ROOT / design["reference_runs"])}
    progress, comparisons, curves = [], [], []
    for name, model, config in planned:
        record, history = inspect_run(run_dir, name, model, config, data)
        prefixes = summarize_prefixes(history, milestones)
        control = prefixes[0]
        identity = {"run": name, "model": model, "train_percent": record["train_percent"],
                    "seed": config["train_seed"]}
        reference = historical[(model, record["train_percent"], config["train_seed"])]
        progress.extend({**identity, **row} for row in prefixes)
        comparisons.append({
            **identity, "epochs": epochs,
            "historical_6_epoch_validation_pct": float(reference["validation_accuracy_pct"]),
            "rerun_6_epoch_validation_pct": control["best_validation_pct"],
            "extended_validation_pct": prefixes[-1]["best_validation_pct"],
            "gain_over_same_run_6_epochs_pp": prefixes[-1]["best_validation_pct"] - control["best_validation_pct"],
            "extended_best_epoch": prefixes[-1]["best_epoch"],
            "trainable_parameters": record["trainable_parameters"],
            "train_indices_sha256": record["train_indices_sha256"],
            "validation_indices_sha256": record["validation_indices_sha256"],
        })
        curves.extend({**identity, **row} for row in history)
    save_csv(run_dir / "validation_progress.csv", progress)
    save_csv(run_dir / "duration_comparison.csv", comparisons)
    save_csv(run_dir / "learning_curves.csv", curves)
    groups = []
    for model, percent in sorted({(r["model"], r["train_percent"]) for r in comparisons}):
        members = [r for r in comparisons if (r["model"], r["train_percent"]) == (model, percent)]
        scores = [r["extended_validation_pct"] for r in members]
        groups.append({"model": model, "train_percent": percent, "seeds": len(members),
                       "validation_mean_pct": mean(scores),
                       "validation_sample_sd_pp": stdev(scores) if len(scores) > 1 else "",
                       "mean_gain_over_6_epochs_pp": mean(r["gain_over_same_run_6_epochs_pp"] for r in members)})
    save_csv(run_dir / "validation_summary.csv", groups)

    os.environ.setdefault("MPLCONFIGDIR", str(run_dir / "matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    percentages = sorted({r["train_percent"] for r in curves})
    fig, axes = plt.subplots(2, len(percentages), figsize=(6 * len(percentages), 7), squeeze=False)
    for column, percent in enumerate(percentages):
        axes[0, column].set_title(f"{percent}% training data")
        for model, color in (("resnet", "#166887"), ("vit", "#B44827")):
            group = [r for r in curves if r["model"] == model and r["train_percent"] == percent]
            for axis, metric, scale in ((axes[0, column], "val_accuracy", 100), (axes[1, column], "val_loss", 1)):
                values = [[float(r[metric]) * scale for r in group if int(r["epoch"]) == epoch]
                          for epoch in range(1, epochs + 1)]
                means = [mean(v) for v in values]
                axis.plot(range(1, epochs + 1), means, label=model, color=color)
                if len(values[0]) > 1:
                    spread = [stdev(v) for v in values]
                    axis.fill_between(range(1, epochs + 1), [m - s for m, s in zip(means, spread)],
                                      [m + s for m, s in zip(means, spread)], color=color, alpha=0.15)
        for axis in axes[:, column]:
            axis.axvline(6, color="gray", linestyle="--", linewidth=1)
            axis.grid(alpha=0.2)
            axis.set_xlabel("Epoch")
        axes[0, column].legend()
    axes[0, 0].set_ylabel("Validation accuracy (%)")
    axes[1, 0].set_ylabel("Validation cross-entropy")
    fig.suptitle("Training duration control | fixed stage 4 settings | validation only")
    fig.tight_layout()
    fig.savefig(run_dir / "duration_curves.png", dpi=160, facecolor="white")
    plt.close(fig)
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--fractions", nargs="+", type=float)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--run-name", default="accuracy-audit")
    args = parser.parse_args()
    if not Path("/kaggle/working").is_dir() or not Path("/kaggle/input").is_dir():
        parser.error("This runner is for Kaggle only. Import kaggle/accuracy_audit.ipynb on Kaggle.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("run-name must contain only letters, numbers, underscores and hyphens.")
    sys.path.insert(0, str(ROOT))
    import torch
    from scripts.stage4 import training_run, write_once
    from scripts.train import write_json
    from src.data import CifarDataModule

    if not torch.cuda.is_available():
        parser.error("Enable a Kaggle GPU accelerator. CPU training is disabled for this audit.")
    design = read_json(ROOT / "configs/accuracy_audit.json")
    frozen = read_json(ROOT / design["frozen_config"])
    reference = read_json(ROOT / design["reference_protocol"])
    if frozen["protocol_sha256"] != digest(ROOT / design["reference_protocol"]):
        raise ValueError("Reference configurations and protocol do not match.")
    for source, expected in reference["source_sha256"].items():
        if digest(ROOT / source) != expected:
            raise ValueError(f"The controlled trainer or model has changed: {source}")
    epochs = args.epochs if args.epochs is not None else design["epochs"]
    fractions = args.fractions if args.fractions is not None else design["fractions"]
    seeds = args.seeds if args.seeds is not None else design["seeds"]
    planned = build_plan(frozen["models"], epochs, fractions, seeds)
    data = CifarDataModule()
    if data.config != reference["data"] or digest(ROOT / data.config["indices_dir"] / "manifest.json") != reference["manifest_sha256"]:
        raise ValueError("Dataset configuration or saved indices differ from stage 4.")
    run_dir = Path("/kaggle/working") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = {"design": design, "epochs": epochs, "fractions": fractions, "seeds": seeds,
            "models": frozen["models"], "reference_frozen_sha256": digest(ROOT / design["frozen_config"]),
            "reference_protocol_sha256": digest(ROOT / design["reference_protocol"]),
            "source_sha256": reference["source_sha256"], "runner_sha256": digest(Path(__file__)),
            "data": data.config, "manifest_sha256": reference["manifest_sha256"],
            "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0),
            "interpretation": "Use the same-run six-epoch prefix as the duration control; historical scores may vary with hardware/runtime. Test is not evaluated."}
    write_once(run_dir / "protocol.json", lock)
    write_once(run_dir / "data_config.json", data.config)
    output_zip = Path("/kaggle/working") / f"{args.run_name}-results.zip"
    print(f"{len(planned)} runs | {epochs} epochs | {torch.cuda.get_device_name(0)} | validation only", flush=True)
    print("Learning rate stays constant, exactly as in stage 4. No scheduler or new augmentation is introduced.", flush=True)
    for name, model, config in planned:
        training_run(run_dir, name, model, config, "cuda", 4)
        pack_results(run_dir, output_zip)
    comparisons = export_report(run_dir, planned, data, design, epochs)
    write_json(run_dir / "completion.json", {"completed_runs": len(planned), "test_evaluated": False,
               "epochs": epochs, "seeds": seeds, "fractions": fractions,
               "comparison": "Best validation within each prefix, paired by architecture, fraction and seed",
               "artifacts_sha256": {p.relative_to(run_dir).as_posix(): digest(p) for p in sorted(run_dir.rglob("*"))
                                    if p.is_file() and p.name != "completion.json" and "matplotlib-cache" not in p.parts}})
    pack_results(run_dir, output_zip)
    for row in comparisons:
        print(f"{row['run']}: 6 epochs {row['rerun_6_epoch_validation_pct']:.2f}% -> "
              f"{epochs} epochs {row['extended_validation_pct']:.2f}% "
              f"({row['gain_over_same_run_6_epochs_pp']:+.2f} pp)", flush=True)


if __name__ == "__main__":
    main()
