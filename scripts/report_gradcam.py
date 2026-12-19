"""Reproduce Figure 6 from the seed-0 ResNet-20 checkpoint and CIFAR-10 test images."""

import argparse
from io import BytesIO
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

from scripts.report_figures import CLASSES, INK, OUT, STAGE5, show
from scripts.report_spatial import RUNS, checkpoint
from scripts.stage4_report import csv_rows
from src.data import CifarDataModule


def gradcam(model, images):
    """Return logits and per-image Grad-CAM maps for the predicted classes."""
    if model.training:
        raise ValueError("Grad-CAM requires an evaluation-mode ResNet")

    features = []
    with model.stage3.register_forward_hook(lambda _module, _inputs, out: features.append(out)):
        logits = model(images)
    activation, = features
    # Each image contributes its own predicted-class logit, before softmax.
    scores = logits.gather(1, logits.argmax(1, keepdim=True))
    gradient, = torch.autograd.grad(scores.sum(), activation)
    weights = gradient.mean(dim=(-2, -1), keepdim=True)
    maps = (weights * activation.detach()).sum(dim=1).relu()
    peaks = maps.amax(dim=(-2, -1), keepdim=True)
    if not maps.isfinite().all() or (peaks <= 0).any():
        raise ValueError("Expected a finite, positive Grad-CAM peak for each example")
    return logits.detach(), maps / peaks


def examples():
    """Match the cat and frog pairs shown in the preceding attention figure."""
    records = csv_rows(STAGE5 / "attention_examples.csv")
    rows = [r for label in ("cat", "frog") for r in records if r["true_class"] == label]
    indices = [int(r["test_index"]) for r in rows]
    if indices != [61, 0, 5, 4]:
        raise ValueError(f"Unexpected Figure 6 test indices: {indices}")

    model, _ = checkpoint("main/resnet-p100-s0")
    data = CifarDataModule(RUNS / "data_config.json")
    test = data.dataset("test")
    images, labels, ids = zip(*(test[i] for i in indices))
    logits, maps = gradcam(model, torch.stack(images))
    confidence, predicted = logits.softmax(1).max(1)
    classes = data.test_raw.classes
    for i, row in enumerate(rows):
        if (ids[i] != row["image_id"] or classes[labels[i]] != row["true_class"]
                or classes[predicted[i].item()] != row["resnet_prediction"]):
            raise ValueError(f"Image or prediction mismatch for {ids[i]}")
    np.testing.assert_allclose(confidence.numpy() * 100,
                               [float(r["resnet_confidence_pct"]) for r in rows], atol=1e-3)
    return rows, data.test_raw.data[indices], maps.numpy()


def render_pdf(rows, pixels, maps):
    # Layout in points for one 7.7 cm ACL column. Keep the original 8x8 grid visible.
    width, height, tile = 7.7 * 72 / 2.54, 157, 49

    def box(x, y, w, h):
        return x / width, y / height, w / width, h / height

    with matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 8.5, "text.color": INK,
                                "xtick.color": INK, "axes.edgecolor": INK}):
        fig = Figure(figsize=(width / 72, height / 72))
        for i, (row, image, cam) in enumerate(zip(rows, pixels, maps)):
            x = width / 4 * (i + .5)
            fig.text(x / width, (height - 9) / height, row["test_index"].zfill(5),
                     ha="center", weight="bold")
            show(fig, box(x - tile / 2, 94, tile, tile), image)
            plot = show(fig, box(x - tile / 2, 42, tile, tile), cam, cmap="inferno", vmin=0, vmax=1)
            prediction = row["resnet_prediction"]
            correct = prediction == row["true_class"]
            fig.text(x / width, 30 / height, CLASSES[prediction], ha="center",
                     color=INK if correct else "#ac391e", weight="bold" if correct else "normal")
        bar = fig.colorbar(plot, cax=fig.add_axes(box(97, 16, 115, 5)), orientation="horizontal",
                           ticks=[0, .25, .5, .75, 1],
                           format=FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        bar.ax.tick_params(length=2, labelsize=8, pad=2)
        bar.outline.set_visible(False)
        fig.text(3 / width, 15 / height, "Grad-CAM chuẩn hóa", fontsize=8, ha="left")
        pdf = BytesIO()
        fig.savefig(pdf, format="pdf", dpi=300, metadata={
            "CreationDate": None, "Title": "Grad-CAM – ResNet-20, CIFAR-10",
            "Subject": "stage3, predicted-class logits, 45,000 train images, seed 0, epoch 6. "
                       "Each map is divided by its maximum.",
        })
        return pdf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "gradcam.pdf", help="Figure PDF path")
    parser.add_argument("--check", action="store_true", help="Compare PDF bytes without writing")
    args = parser.parse_args()
    torch.set_num_threads(4)
    pdf = render_pdf(*examples())
    if args.check:
        if not args.output.is_file() or args.output.read_bytes() != pdf:
            raise SystemExit(f"Missing or different Grad-CAM PDF: {args.output}")
        print(f"Identical Grad-CAM PDF: {args.output}")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(pdf)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
