"""Check ViT attention, gradients, and memorization on a tiny CIFAR-10 train subset."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.data import CifarDataModule, IndexedImages, PROJECT_ROOT, collate_images, seed_everything
from src.splits import stable_index_hash, subset_key
from src.vit import VisionTransformer, count_parameters


def check_attention(model, images, num_classes):
    model.eval()
    images = images[:2]
    with torch.inference_mode():
        patches = model.patch_embed(images)
        logits, attention = model(images, return_attention=True)
        torch.testing.assert_close(logits, model(images))

    if model.patch_embed.patch_size != (4, 4) or patches.shape != (2, 64, 64):
        raise RuntimeError("Expected 64 patch tokens of width 64 from each 32x32 image.")
    if logits.shape != (2, num_classes) or not logits.isfinite().all():
        raise RuntimeError("ViT must return finite logits for all classes.")
    if len(attention) != 4:
        raise RuntimeError("Expected an attention tensor for each of the four layers.")
    for weights in attention:
        if weights.shape != (2, 4, 65, 65):
            raise RuntimeError("Expected four attention heads over 64 patches and one class token.")
        if not weights.isfinite().all() or (weights < 0).any():
            raise RuntimeError("Attention weights must be finite and nonnegative.")
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
    return {
        "patch_size": list(model.patch_embed.patch_size),
        "patch_shape": list(patches.shape),
        "logit_shape": list(logits.shape),
        "attention_shapes": [list(weights.shape) for weights in attention],
        "attention_normalized": True,
        "logits_match_with_attention": True,
    }


@torch.inference_mode()
def score(model, images, labels, criterion, step):
    model.eval()
    logits = model(images)
    return {
        "step": step,
        "loss": criterion(logits, labels).item(),
        "accuracy": logits.argmax(dim=1).eq(labels).float().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="New folder for the diagnostic report")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=300)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.max_steps < 1:
        parser.error("--cpu-threads and --max-steps must be positive")
    if args.run_dir.exists():
        parser.error("--run-dir already exists. Choose a new folder.")

    seed = 0
    samples_per_class = 2
    source_key = subset_key(seed, 0.1)
    torch.set_num_threads(args.cpu_threads)
    seed_everything(seed)
    data = CifarDataModule()
    source_indices = data.indices[source_key]
    targets = np.asarray(data.train_raw.targets)[source_indices]
    class_names = data.manifest["class_names"]
    chosen = [source_indices[targets == label][:samples_per_class] for label in range(len(class_names))]
    if any(len(indices) != samples_per_class for indices in chosen):
        raise RuntimeError("The training subset has too few samples per class.")
    tiny_indices = np.sort(np.concatenate(chosen))
    # Fixed inputs make this a memorization check, so reuse validation's transform.
    dataset = IndexedImages(data.train_raw, tiny_indices, data.eval_transform, "train")
    batch = collate_images([dataset[i] for i in range(len(dataset))])
    images, labels = batch["images"], batch["labels"]

    pilot_path = PROJECT_ROOT / "configs/vit_pilot.json"
    pilot_config = json.loads(pilot_path.read_text(encoding="utf-8"))
    model_args = {**pilot_config["model"], "num_classes": len(class_names)}
    model = VisionTransformer(**model_args)
    attention = check_attention(model, images, len(class_names))
    optimizer_args = {"lr": 0.002, "weight_decay": 0.0}
    optimizer = torch.optim.AdamW(model.parameters(), **optimizer_args)
    criterion = nn.CrossEntropyLoss()
    history = [score(model, images, labels, criterion, step=0)]
    target_accuracy, target_loss = 1.0, 0.1
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}

    args.run_dir.mkdir(parents=True)
    print(f"ViT memorization check: {len(dataset)} images, {samples_per_class} per class", flush=True)
    start = perf_counter()
    for step in range(1, args.max_steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        loss.backward()
        if step == 1:
            for name, parameter in trainable.items():
                if parameter.grad is None or not parameter.grad.isfinite().all():
                    raise RuntimeError(f"Missing or non-finite gradient: {name}")
        optimizer.step()

        if step % 10 == 0 or step == args.max_steps:
            result = score(model, images, labels, criterion, step)
            history.append(result)
            print(f"step {step}: loss={result['loss']:.4f}, accuracy={result['accuracy']:.0%}", flush=True)
            if result["accuracy"] >= target_accuracy and result["loss"] < target_loss:
                break

    final = history[-1]
    passed = final["accuracy"] >= target_accuracy and final["loss"] < target_loss
    report = {
        "passed": passed,
        "source_index_key": source_key,
        "source_index_sha256": data.manifest["files"][source_key]["sha256"],
        "train_seed": seed,
        "samples_per_class": samples_per_class,
        "class_names": class_names,
        "image_ids": batch["image_ids"],
        "labels": labels.tolist(),
        "indices_sha256": stable_index_hash(tiny_indices),
        "preprocessing": "ToTensor and normalization from configs/data.json, with no random augmentation",
        "normalization_mean": data.config["normalization_mean"],
        "normalization_std": data.config["normalization_std"],
        "model_args": model_args,
        "trainable_parameters": count_parameters(model),
        "attention": attention,
        "finite_gradient_tensors_first_step": len(trainable),
        "optimizer": {"name": "AdamW", **optimizer_args},
        "max_steps": args.max_steps,
        "target_accuracy": target_accuracy,
        "target_loss_below": target_loss,
        "history": history,
        "optimizer_steps": step,
        "run_seconds": perf_counter() - start,
        "runtime": {"torch": str(torch.__version__), "device": "cpu", "cpu_threads": args.cpu_threads},
    }
    report_path = args.run_dir / "summary.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Diagnostic report: {report_path}", flush=True)
    if not passed:
        raise SystemExit("ViT did not meet the tiny-train memorization target.")


if __name__ == "__main__":
    main()
