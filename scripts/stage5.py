"""Analyze frozen CIFAR-10 checkpoints, generalization gaps, and ViT attention."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.stage4 import digest, final_runs, read_json, write_once
from scripts.stage4_report import inspect_run, save_csv
from scripts.train import MODELS, run_epoch, write_json
from src.data import CifarDataModule, IndexedImages, PROJECT_ROOT, collate_images
from src.splits import subset_key


def load_model(folder, device):
    config = read_json(folder / "run_config.json")
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    summary = read_json(folder / "summary.json")
    if (state["model"] != config["model"] or state["model_args"] != config["model_args"]
            or state["class_names"] != config["class_names"]
            or state["epoch"] != summary["best_epoch"]
            or state["val_accuracy"] != summary["best_val_accuracy"]):
        raise ValueError(f"Checkpoint metadata mismatch in {folder}")
    model_type = next(cls for cls in MODELS.values() if cls.__name__ == config["model"])
    model = model_type(**state["model_args"]).to(device)
    model.load_state_dict(state["model_state_dict"])
    if sum(p.numel() for p in model.parameters()) != config["trainable_parameters"]:
        raise ValueError(f"Parameter count mismatch in {folder}")
    return model.eval()


def predict(model, loader, device):
    probabilities, labels, image_ids = [], [], []
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["images"].to(device))
            probabilities.append(logits.softmax(dim=1).cpu().numpy())
            labels.append(batch["labels"].numpy())
            image_ids.extend(batch["image_ids"])
    probabilities = np.concatenate(probabilities)
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Invalid predicted probabilities")
    return {"probabilities": probabilities, "labels": np.concatenate(labels),
            "image_ids": np.asarray(image_ids), "predictions": probabilities.argmax(axis=1)}


def inspect_predictions(predictions, saved_test, data):
    labels = predictions["labels"]
    if not np.array_equal(labels, data.test_raw.targets):
        raise ValueError("Test predictions have different labels or image ordering")
    expected_ids = np.asarray([f"test:{index:05d}" for index in range(len(labels))])
    if not np.array_equal(predictions["image_ids"], expected_ids):
        raise ValueError("Test image IDs are out of order")
    correct = int((predictions["predictions"] == labels).sum())
    if correct != saved_test["test_correct"] or len(labels) != saved_test["test_n"]:
        raise ValueError("Recomputed predictions differ from stage 4 test accuracy")


def analyze_run(root, cache, name, config, data, test_loader, device):
    folder = root / name
    saved_test = read_json(folder / "test_evaluation.json")
    checkpoint_hash = digest(folder / "best.pt")
    if saved_test["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Stage 4 score references another checkpoint in {folder}")
    destination = cache / Path(name).name
    if destination.exists():
        metrics = read_json(destination / "metrics.json")
        with np.load(destination / "test_predictions.npz", allow_pickle=False) as archive:
            predictions = dict(archive)
    else:
        model = load_model(folder, device)
        predictions = predict(model, test_loader, device)
        inspect_predictions(predictions, saved_test, data)
        key = subset_key(config["data_seed"], config["fraction"])
        train = IndexedImages(data.train_raw, data.indices[key], data.eval_transform, "train")
        loader = DataLoader(train, batch_size=data.config["batch_size"], shuffle=False,
                            num_workers=data.config["num_workers"], collate_fn=collate_images)
        train_loss, train_accuracy, _ = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
        val_loss, val_accuracy, _ = run_epoch(model, data.loader("validation"), nn.CrossEntropyLoss(), device)
        metrics = {
            "checkpoint_sha256": checkpoint_hash, "best_epoch": read_json(folder / "summary.json")["best_epoch"],
            "train_n": len(train), "validation_n": len(data.indices["validation"]),
            "train_eval_accuracy_pct": 100 * train_accuracy, "validation_eval_accuracy_pct": 100 * val_accuracy,
            "train_eval_loss": train_loss, "validation_eval_loss": val_loss,
            "accuracy_gap_pp": 100 * (train_accuracy - val_accuracy), "loss_gap": val_loss - train_loss,
            "test_accuracy_pct": saved_test["test_accuracy_pct"],
        }
        with TemporaryDirectory(dir=cache, prefix="evaluating-") as temp:
            working = Path(temp)
            np.savez_compressed(working / "test_predictions.npz", **predictions)
            write_json(working / "metrics.json", metrics)
            working.rename(destination)
    if metrics["checkpoint_sha256"] != checkpoint_hash:
        raise ValueError(f"Cached predictions reference another checkpoint in {folder}")
    inspect_predictions(predictions, saved_test, data)
    return metrics, predictions


def attention_maps(weights, grid_size):
    """Mean-head CLS attention and residual-aware rollout, each normalized over patches."""
    if weights.ndim != 5 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("Expected attention [layers, batch, heads, query, key]")
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Attention contains invalid weights")
    if not torch.allclose(weights.sum(dim=-1), torch.ones_like(weights[..., 0]), atol=1e-5):
        raise ValueError("Attention rows must sum to one")
    layers = weights.mean(dim=2)
    tokens = layers.shape[-1]
    if tokens != grid_size[0] * grid_size[1] + 1:
        raise ValueError("Attention token count differs from the patch grid")
    identity = torch.eye(tokens, dtype=layers.dtype, device=layers.device)
    joint = identity.expand(layers.shape[1], -1, -1)
    for layer in layers:
        augmented = layer + identity
        augmented = augmented / augmented.sum(dim=-1, keepdim=True)
        joint = augmented @ joint
    direct = layers[-1, :, 0, 1:]
    rollout = joint[:, 0, 1:]
    direct = direct / direct.sum(dim=-1, keepdim=True)
    rollout = rollout / rollout.sum(dim=-1, keepdim=True)
    return direct.reshape(-1, *grid_size), rollout.reshape(-1, *grid_size)


def export_attention(root, data, results, output, device):
    vit = results[("vit", 100, 0)]
    cnn = results[("resnet", 100, 0)]
    classes = data.manifest["class_names"]
    labels, predictions = vit["labels"], vit["predictions"]
    indices = []
    for correct in (True, False):
        for label in range(len(classes)):
            candidates = np.flatnonzero((labels == label) & ((predictions == labels) == correct))
            if not len(candidates):
                raise ValueError(f"No example with correct={correct} for {classes[label]}")
            indices.append(int(candidates[0]))
    images = torch.stack([data.eval_transform(data.test_raw[index][0]) for index in indices]).to(device)
    model = load_model(root / "main/vit-p100-s0", device)
    with torch.inference_mode():
        logits, layers = model(images, return_attention=True)
        torch.testing.assert_close(logits, model(images), rtol=0, atol=0)
        torch.testing.assert_close(logits.softmax(dim=1).cpu(), torch.from_numpy(vit["probabilities"][indices]),
                                   rtol=1e-4, atol=1e-6)
        weights = torch.stack(layers)
        direct, rollout = attention_maps(weights, model.patch_embed.grid_size)
    weights, direct, rollout = (x.cpu().numpy() for x in (weights, direct, rollout))
    records = []
    for offset, index in enumerate(indices):
        pred, cnn_pred = int(predictions[index]), int(cnn["predictions"][index])
        records.append({
            "array_index": offset, "image_id": str(vit["image_ids"][index]), "test_index": index,
            "true_class": classes[int(labels[index])], "vit_prediction": classes[pred],
            "vit_correct": bool(pred == labels[index]), "vit_confidence_pct": 100 * float(vit["probabilities"][index, pred]),
            "resnet_prediction": classes[cnn_pred], "resnet_correct": bool(cnn_pred == labels[index]),
            "resnet_confidence_pct": 100 * float(cnn["probabilities"][index, cnn_pred]),
        })
    np.savez_compressed(output / "attention_weights.npz", weights=weights, direct=direct, rollout=rollout,
                        image_ids=vit["image_ids"][indices])
    save_csv(output / "attention_examples.csv", records)
    return records, direct, rollout


def export_tables(records, results, classes, output):
    confusion_rows, class_rows, summary_rows, top_errors, gap_groups = [], [], [], [], []
    matrices = {}
    for (model, percent, seed), prediction in results.items():
        count = len(classes)
        matrix = np.bincount(count * prediction["labels"] + prediction["predictions"],
                             minlength=count * count).reshape(count, count)
        matrices[(model, percent, seed)] = matrix
        for true, label in enumerate(classes):
            class_rows.append({"model": model, "train_percent": percent, "seed": seed, "class": label,
                               "test_n": int(matrix[true].sum()), "correct": int(matrix[true, true]),
                               "recall_pct": 100 * float(matrix[true, true] / matrix[true].sum())})
            for predicted, target in enumerate(classes):
                confusion_rows.append({"model": model, "train_percent": percent, "seed": seed,
                                       "true_class": label, "predicted_class": target,
                                       "count": int(matrix[true, predicted])})
    for model in ("resnet", "vit"):
        for percent in (10, 50, 100):
            group = np.stack([matrices[(model, percent, seed)] for seed in (0, 1, 2)])
            pooled = group.sum(axis=0)
            for index, label in enumerate(classes):
                scores = 100 * group[:, index, index] / group[:, index, :].sum(axis=1)
                summary_rows.append({"model": model, "train_percent": percent, "class": label,
                                     "recall_mean_pct": float(scores.mean()), "recall_sd_pp": float(scores.std(ddof=1))})
            pairs = [(i, j) for i in range(len(classes)) for j in range(len(classes)) if i != j]
            for rank, (i, j) in enumerate(sorted(pairs, key=lambda ij: (-pooled[ij], *ij))[:5], start=1):
                top_errors.append({"model": model, "train_percent": percent, "rank": rank,
                                   "true_class": classes[i], "predicted_class": classes[j],
                                   "count_over_three_seeds": int(pooled[i, j]),
                                   "class_error_pct": 100 * float(pooled[i, j] / pooled[i].sum())})
            members = [r for r in records if r["model"] == model and r["train_percent"] == percent]
            summary = {"model": model, "train_percent": percent, "seeds": len(members)}
            for field in ("train_eval_accuracy_pct", "validation_eval_accuracy_pct", "accuracy_gap_pp",
                          "train_eval_loss", "validation_eval_loss", "loss_gap", "test_accuracy_pct"):
                values = [r[field] for r in members]
                summary[field + "_mean"] = float(np.mean(values))
                summary[field + "_sd"] = float(np.std(values, ddof=1))
            gap_groups.append(summary)
    save_csv(output / "confusion_counts.csv", confusion_rows)
    save_csv(output / "class_recall.csv", class_rows)
    save_csv(output / "class_recall_summary.csv", summary_rows)
    save_csv(output / "top_confusions.csv", top_errors)
    save_csv(output / "evaluation_metrics.csv", records)
    save_csv(output / "generalization_summary.csv", gap_groups)
    return matrices, summary_rows, gap_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_ROOT / "runs/stage4-kaggle")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports/stage5")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "runs/stage5")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cpu")
    root, output, cache = (p.resolve() for p in (args.run_dir, args.output_dir, args.cache_dir))
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    protocol = read_json(root / "protocol.json")
    frozen = read_json(root / "frozen.json")
    if frozen["protocol_sha256"] != digest(root / "protocol.json"):
        raise ValueError("Frozen selections refer to another protocol")
    for filename, checksum in protocol["source_sha256"].items():
        if digest(PROJECT_ROOT / filename) != checksum:
            raise ValueError(f"Training source differs from the frozen experiment: {filename}")
    data = CifarDataModule(root / "data_config.json")
    if (data.config != protocol["data"]
            or digest(PROJECT_ROOT / data.config["indices_dir"] / "manifest.json") != protocol["manifest_sha256"]):
        raise ValueError("Data configuration or saved indices differ from stage 4")
    planned = [(n, m, c) for n, m, c in final_runs(protocol["design"], frozen["models"]) if n.startswith("main/")]
    if {(m, c["fraction"], c["train_seed"]) for _, m, c in planned} != {
        (m, f, s) for m in ("resnet", "vit") for f in (0.1, 0.5, 1.0) for s in (0, 1, 2)
    }:
        raise ValueError("Expected the full 18-run experiment")
    for name, model, config in planned:
        inspect_run(root, name, model, config, data)
    identity = {"protocol_sha256": digest(root / "protocol.json"), "frozen_sha256": digest(root / "frozen.json"),
                "checkpoints": {n: digest(root / n / "best.pt") for n, _, _ in planned},
                "analysis_source_sha256": digest(Path(__file__)), "device": str(device), "torch": str(torch.__version__),
                "cpu_threads": args.cpu_threads,
                "evaluation": "Best validation checkpoint, eval mode, identical normalization, no train augmentation",
                "confusion": "Rows are truth, columns are predictions. Per-seed counts and row percentages pooled over 3 seeds",
                "attention_selection": "ViT 100%, seed 0. First test ID per true class for each correct/error outcome",
                "attention_maps": "Last-layer mean-head CLS to patches; rollout mean-head attention plus identity, row normalized, multiplied last to first. Normalize both over 64 patches"}
    write_once(cache / "identity.json", identity)
    write_once(output / "identity.json", identity)
    test_loader = data.loader("test")
    records, results = [], {}
    for name, model, config in planned:
        print(f"Analyzing {name}", flush=True)
        metrics, predictions = analyze_run(root, cache, name, config, data, test_loader, device)
        record = {"run": name, "model": model, "train_percent": round(100 * config["fraction"]),
                  "seed": config["train_seed"], **metrics}
        records.append(record)
        results[(model, record["train_percent"], record["seed"])] = predictions
        print(f"Train/validation {metrics['train_eval_accuracy_pct']:.2f}% / "
              f"{metrics['validation_eval_accuracy_pct']:.2f}% | test {metrics['test_accuracy_pct']:.2f}%", flush=True)
    classes = data.manifest["class_names"]
    matrices, class_summary, gaps = export_tables(records, results, classes, output)
    examples, direct, rollout = export_attention(root, data, results, output, device)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib-cache"))
    from scripts.stage5_figures import plot_attention, plot_comparisons, plot_confusions
    plot_confusions(matrices, classes, output)
    plot_comparisons(class_summary, gaps, classes, output)
    plot_attention(examples, direct, rollout, data, output)
    write_json(output / "completion.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
               "main_runs": len(records), "test_predictions": len(records) * len(test_loader.dataset),
               "attention_examples": len(examples), "artifacts_sha256": {
                   path.name: digest(path) for path in sorted(output.iterdir()) if path.name != "completion.json" and path.is_file()}})
    print(f"Stage 5 results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
