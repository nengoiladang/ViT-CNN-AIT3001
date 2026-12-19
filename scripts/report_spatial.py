"""Reproduce the attention and patch permutation results in the final paper."""

import numpy as np
import torch
from torch.nn import functional as F

from scripts.stage4 import digest, read_json
from scripts.stage4_report import csv_rows
from scripts.stage5 import attention_maps, load_model
from scripts.train import write_json
from src.data import CifarDataModule, PROJECT_ROOT


RUNS = PROJECT_ROOT / "runs/stage4-kaggle"
STAGE5 = PROJECT_ROOT / "reports/stage5"
OUTPUT = PROJECT_ROOT / "reports/supplementary"


def checkpoint(name):
    folder = RUNS / name
    sha = digest(folder / "best.pt")
    expected = read_json(folder / "test_evaluation.json")["checkpoint_sha256"]
    if sha != expected or (name.startswith("main/") and
                           sha != read_json(STAGE5 / "identity.json")["checkpoints"][name]):
        raise ValueError(f"Checkpoint mismatch for {name}")
    return load_model(folder, "cpu"), sha


def summarize_maps(values, correct):
    """Separate frequency of maxima from average patch weight, in row-major order."""
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid attention weights")
    np.testing.assert_allclose(values.sum(axis=(1, 2)), 1, atol=1e-6)
    rows = values.reshape(len(values), -1).argmax(1) // values.shape[2]
    groups = {"all": rows, "correct": rows[correct], "wrong": rows[~correct]}
    return {
        "peak_count_by_row": {k: np.bincount(v, minlength=8).tolist() for k, v in groups.items()},
        "mean_patch_pct": (100 * values.mean(axis=0, dtype=np.float64)).round(8).tolist(),
    }


@torch.inference_mode()
def measure_attention(data, seed):
    name = f"vit-p100-s{seed}"
    model, sha = checkpoint(f"main/{name}")
    predictions, direct, rollout = [], [], []
    for batch in data.loader("test"):
        logits, layers = model(batch["images"], return_attention=True)
        predictions.append(logits.argmax(1).numpy())
        last, flow = attention_maps(torch.stack(layers), model.patch_embed.grid_size)
        direct.append(last.numpy())
        rollout.append(flow.numpy())

    labels = np.asarray(data.test_raw.targets)
    predicted = np.concatenate(predictions)
    with np.load(PROJECT_ROOT / "runs/stage5" / name / "test_predictions.npz") as saved:
        np.testing.assert_array_equal(labels, saved["labels"])
        np.testing.assert_array_equal(predicted, saved["predictions"])
    correct = predicted == labels
    maps = {"direct": np.concatenate(direct), "rollout": np.concatenate(rollout)}
    if seed == 0:
        indices = [int(r["test_index"]) for r in csv_rows(STAGE5 / "attention_examples.csv")]
        with np.load(STAGE5 / "attention_weights.npz") as examples:
            for method, values in maps.items():
                np.testing.assert_allclose(values[indices], examples[method], atol=1e-6)
    return {"checkpoint_sha256": sha, "test_n": len(labels), "correct": int(correct.sum()),
            **{k: summarize_maps(v, correct) for k, v in maps.items()}}


def permute_patches(images, order):
    """Output patch j is input patch order[j]. Preserve all pixels within each 4x4 patch."""
    patches = F.unfold(images, kernel_size=4, stride=4)
    return F.fold(patches[:, :, order], images.shape[-2:], kernel_size=4, stride=4)


@torch.inference_mode()
def measure_permutation(data, name, order):
    model, sha = checkpoint(name)
    n = before = after = changed = 0
    max_delta = 0.0
    for batch in data.loader("validation"):
        images, labels = batch["images"], batch["labels"]
        original = model(images)
        shuffled = model(permute_patches(images, order))
        p, q = original.argmax(1), shuffled.argmax(1)
        n += len(labels)
        before += (p == labels).sum().item()
        after += (q == labels).sum().item()
        changed += (p != q).sum().item()
        max_delta = max(max_delta, (original - shuffled).abs().max().item())
    run = read_json(RUNS / name / "summary.json")
    if before != round(n * run["best_val_accuracy"]):
        raise ValueError(f"Original validation score mismatch for {name}")
    return {"checkpoint_sha256": sha, "epoch": run["best_epoch"], "n": n,
            "correct_before": before, "correct_after": after, "changed_predictions": changed,
            "max_logit_difference": max_delta}


def main():
    torch.set_num_threads(4)
    data = CifarDataModule(RUNS / "data_config.json")
    results = {}
    for seed in range(3):
        results[str(seed)] = measure_attention(data, seed)
        print(f"ViT seed {seed}: {results[str(seed)]['correct']} correct on test", flush=True)

    order = torch.randperm(64, generator=torch.Generator().manual_seed(42))
    probes = {}
    for name in ("main/resnet-p100-s0", "main/vit-p100-s0", "ablation/vit-no-pos-p100-s0"):
        probes[name] = measure_permutation(data, name, order)
        print(f"{name}: {probes[name]['changed_predictions']} changed predictions", flush=True)
    write_json(OUTPUT / "attention_by_seed.json", results)
    write_json(OUTPUT / "patch_permutation.json",
               {"permutation_seed": 42, "permutation": order.tolist(), "validation": probes})


if __name__ == "__main__":
    main()
