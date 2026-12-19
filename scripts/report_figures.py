"""Create print-sized figures for reports/final without changing the original experiment exports."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np
import torch

from scripts.report_spatial import permute_patches
from scripts.stage4 import read_json
from scripts.stage4_report import csv_rows
from scripts.stage5_figures import MODEL_STYLES
from src.data import CifarDataModule, PROJECT_ROOT


REPORTS = PROJECT_ROOT / "reports"
STAGE5 = REPORTS / "stage5"
SUPP = REPORTS / "supplementary"
OUT = REPORTS / "final/figures"
CLASSES = dict(airplane="Máy bay", automobile="Ô tô", bird="Chim", cat="Mèo", deer="Hươu",
               dog="Chó", frog="Ếch", horse="Ngựa", ship="Tàu", truck="Xe tải")
WIDTH = 16 / 2.54  # Full text width in inches. Single columns are 7.7 cm.
INK = "#172f43"
GRID = "#d7e0e6"


def decimal(value, places=2):
    return f"{value:.{places}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)


def test_accuracy():
    summary = csv_rows(REPORTS / "stage4-kaggle/main_summary.csv")
    fig, ax = plt.subplots(figsize=(7.7/2.54, 2.28))
    fig.subplots_adjust(left=.17, bottom=.22, top=.81, right=.97)
    percentages = [10, 50, 100]
    for (model, label, color), marker, dy in zip(MODEL_STYLES, ("o", "s"), (10, -11)):
        group = {int(r["train_percent"]): r for r in summary if r["model"] == model}
        scores = [float(group[p]["test_accuracy_mean_pct"]) for p in percentages]
        sd = [float(group[p]["test_accuracy_sd_pp"]) for p in percentages]
        ax.errorbar(percentages, scores, yerr=sd, color=color, marker=marker, ms=4, lw=1.4,
                    label=label, capsize=3, linestyle="-" if model == "resnet" else "--")
        for p, accuracy in zip(percentages, scores):
            ax.annotate(decimal(accuracy), (p, accuracy), xytext=(0, dy), textcoords="offset points",
                        ha="center", va="center", color=color, fontsize=8)
    ax.set(xlim=(-3, 113), ylim=(18, 89), ylabel="Độ chính xác (%)", xlabel="Dữ liệu huấn luyện")
    ax.set_xticks(percentages, [f"{p}%" for p in percentages])
    ax.grid(axis="y", color=GRID, lw=.5)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", frameon=False, ncol=2)
    save(fig, "test_accuracy")


def learning_curves():
    rows = csv_rows(REPORTS / "stage4-kaggle/learning_curves.csv")
    epochs = np.arange(1, 7)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.65), sharex=True, sharey="row")
    fig.subplots_adjust(left=.102, right=.985, bottom=.13, top=.82, hspace=.16, wspace=.12)
    for col, pct in enumerate((10, 50, 100)):
        axes[0, col].set_title(f"{pct}% dữ liệu", fontweight="bold")
        for model, label, color in MODEL_STYLES:
            group = [r for r in rows if r["model"] == model and int(r["train_percent"]) == pct]
            for ax, metric in zip(axes[:, col], ("accuracy", "loss")):
                for split, style, name in (("train", "--", "huấn luyện"), ("val", "-", "xác thực")):
                    values = np.array([[float(r[f"{split}_{metric}"]) for r in group
                                        if int(r["epoch"]) == e] for e in epochs])
                    if metric == "accuracy":
                        values *= 100
                    mean, sd = values.mean(1), values.std(1, ddof=1)
                    ax.plot(epochs, mean, style, color=color, lw=1.4, label=f"{label} · {name}")
                    if split == "val":
                        ax.fill_between(epochs, mean-sd, mean+sd, color=color, alpha=.15)
        for ax in axes[:, col]:
            ax.set_xticks(epochs)
            ax.grid(axis="y", color=GRID, lw=.5)
        axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Độ chính xác (%)")
    axes[1, 0].set_ylabel("Cross-entropy")
    axes[1, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: decimal(v, 1)))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4,
               columnspacing=1, handlelength=1.9, handletextpad=.4, frameon=False)
    save(fig, "learning_curves")


def class_recall():
    rows = csv_rows(STAGE5 / "class_recall_summary.csv")
    stats = {(r["model"], int(r["train_percent"]), r["class"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.05), sharey=True)
    fig.subplots_adjust(left=.13, right=.978, top=.805, bottom=.118, wspace=.18)
    for ax, pct in zip(axes, (10, 50, 100)):
        for (model, label, color), dy, marker in zip(MODEL_STYLES, (-.15, .15), ("o", "s")):
            series = [stats[model, pct, name] for name in CLASSES]
            ax.errorbar([float(r["recall_mean_pct"]) for r in series], np.arange(10)+dy,
                        xerr=[float(r["recall_sd_pp"]) for r in series], fmt=marker,
                        color=color, ms=3.5, capsize=1.6, lw=.95, label=label)
        ax.set_title(f"{pct}% dữ liệu", fontweight="bold")
        ax.set_yticks(range(10), CLASSES.values())
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlim(-5, 101)
        ax.set_ylim(9.5, -.5)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.6)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, "class_recall")


def confusions():
    rows = csv_rows(STAGE5 / "confusion_counts.csv")
    for model, _, _ in MODEL_STYLES:
        matrix = np.zeros((10, 10))
        for r in rows:
            if r["model"] == model and r["train_percent"] == "100":
                i, j = (list(CLASSES).index(r[field]) for field in ("true_class", "predicted_class"))
                matrix[i, j] += int(r["count"])
        np.testing.assert_array_equal(matrix.sum(1), 3000)
        proportions = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(WIDTH, 3.55))
        fig.subplots_adjust(left=.145, right=.99, top=.81, bottom=.141)
        img = ax.imshow(proportions, cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(proportions):
            ax.text(j, i, decimal(v, 1), ha="center", va="center", color="white" if v>60 else INK,
                    weight="bold" if i == j else "regular")
        ax.set_xticks(range(10), CLASSES.values(), fontsize=8)
        ax.set_yticks(range(10), CLASSES.values())
        ax.set_xlabel("Nhãn dự đoán", fontweight="bold", labelpad=7)
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_ylabel("Nhãn thật", fontweight="bold")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        add_scale(fig, img, [.52, .077, .45, .029], "Tỷ lệ trong lớp thật (%)", np.arange(0, 101, 20))
        save(fig, f"confusion_{model}")


def add_scale(fig, image, rect, label, ticks):
    x, y, _, h = rect
    cbar = fig.colorbar(image, cax=fig.add_axes(rect), orientation="horizontal", ticks=ticks,
                        format=FuncFormatter(lambda v, _: decimal(v).rstrip("0").rstrip(",")))
    cbar.ax.tick_params(length=2, labelsize=8, pad=2)
    cbar.outline.set_visible(False)
    fig.text(x-.024, y+h/2, label, ha="right", va="center", fontsize=8.5)


def show(fig, rect, values, **kw):
    ax = fig.add_axes(rect)
    ax.set_axis_off()
    return ax.imshow(values, interpolation="nearest", **kw)


def mean_maps():
    stats = read_json(SUPP / "attention_by_seed.json")
    fig = plt.figure(figsize=(7.7/2.54, 2.30))
    for seed in range(3):
        x = .17 + .28 * seed
        fig.text(x+.127, .94, f"Seed {seed}", ha="center", weight="bold")
        for j, (method, name) in enumerate((("direct", "CLS"), ("rollout", "Rollout"))):
            y = .564 - .37*j
            values = stats[str(seed)][method]["mean_patch_pct"]
            image = show(fig, [x, y, .254, .335], values, cmap="magma", vmin=0, vmax=5.5)
            if seed == 0:
                fig.text(.15, y+.167, name, ha="right", va="center", fontsize=8)
    add_scale(fig, image, [.43, .102, .525, .041], "Mỗi mảnh (%)", [0, 1, 2, 3, 4, 5])
    save(fig, "mean_attention")


def examples(data):
    records = csv_rows(STAGE5 / "attention_examples.csv")
    with np.load(STAGE5 / "attention_weights.npz") as archive:
        np.testing.assert_array_equal(archive["image_ids"], [r["image_id"] for r in records])
        direct, flow = (100 * archive[name] for name in ("direct", "rollout"))
    norms = [Normalize(0, float(values.max())) for values in (direct, flow)]
    groups = {"attention_pairs": [r for label in ("cat", "frog") for r in records if r["true_class"] == label],
              "attention_correct": [r for r in records if r["vit_correct"] == "True"],
              "attention_errors": [r for r in records if r["vit_correct"] == "False"]}
    for filename, subset in groups.items():
        pitch = 58 if len(subset) == 4 else 52
        height = 54 + pitch * len(subset)
        fig = plt.figure(figsize=(WIDTH, height/72))
        centers = [.065, .207, .349, .491, .635, .785, .928]
        titles = ["Ảnh gốc", "CLS", "Rollout", "Phủ ảnh", "Nhãn thật", "ViT", "ResNet-20"]
        for x, title in zip(centers, titles):
            fig.text(x, 1-11/height, title, ha="center", weight="bold")
        for i, rec in enumerate(subset):
            idx = int(rec["array_index"])
            image, target = data.test_raw[int(rec["test_index"])]
            if data.test_raw.classes[target] != rec["true_class"]:
                raise ValueError("Incorrect example label")
            top = 1-(18+pitch*i)/height
            y = top-pitch/height/2
            side = pitch-6
            rects = [[x-side/(144*WIDTH), y-side/(2*height), side/(72*WIDTH), side/height]
                     for x in centers[:4]]
            fig.add_artist(Line2D([0, 1], [top, top], color=GRID, lw=.6))
            show(fig, rects[0], image)
            cls = show(fig, rects[1], direct[idx], cmap="magma", norm=norms[0])
            rollout = show(fig, rects[2], flow[idx], cmap="magma", norm=norms[1])
            # Draw the 8x8 weights on their exact 4x4 pixel footprints.
            photo = show(fig, rects[3], image)
            photo.axes.imshow(np.repeat(np.repeat(flow[idx], 4, axis=0), 4, axis=1),
                              cmap="magma", norm=norms[1], interpolation="nearest", alpha=.6)
            fig.text(centers[4], y+2/height, CLASSES[rec["true_class"]], ha="center", weight="bold")
            fig.text(centers[4], y-10/height, rec["test_index"].zfill(5), ha="center")
            for x, model in zip(centers[5:], ("vit", "resnet")):
                correct = rec[model+"_correct"] == "True"
                p = float(rec[model+"_confidence_pct"])
                fig.text(x, y+2/height, CLASSES[rec[model+"_prediction"]], ha="center",
                         color=INK if correct else "#ac391e", weight="bold" if correct else "regular")
                fig.text(x, y-10/height, (decimal(p, 1) if p<99.95 else ">99,9")+"%", ha="center")
        for x, image, label, ticks in ((.15, cls, "CLS (%)", [0, 5, 10, 15, 20]),
                                       (.68, rollout, "Rollout (%)", [0, 1, 2, 3, 4])):
            add_scale(fig, image, [x, 19/height, .285, 6/height], label, ticks + [image.norm.vmax])
        save(fig, filename)


def permutation(data):
    order = torch.tensor(read_json(SUPP / "patch_permutation.json")["permutation"])
    # First validation example of each selected class in the fixed manifest order.
    indices = data.indices["validation"]
    labels = np.asarray(data.train_raw.targets)[indices]
    ids = [indices[np.flatnonzero(labels == data.train_raw.classes.index(name))[0]]
           for name in ("airplane", "frog", "truck")]
    images = torch.from_numpy(data.train_raw.data[ids]).permute(0, 3, 1, 2).float()
    shuffled = permute_patches(images, order)
    fig, axes = plt.subplots(2, 3, figsize=(7.7/2.54, 1.61))
    fig.subplots_adjust(left=.20, bottom=.02, top=.985, right=.995, wspace=.05, hspace=.07)
    for i, (batch, title) in enumerate(((images, "Gốc"), (shuffled, "Hoán vị"))):
        for ax, image in zip(axes[i], batch):
            ax.imshow(image.permute(1, 2, 0).byte().numpy(), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
        axes[i, 0].set_ylabel(title, rotation=0, ha="right", va="center", labelpad=6)
    save(fig, "permutation")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = CifarDataModule()
    with plt.rc_context({"font.size": 8.5, "pdf.fonttype": 42, "axes.titlesize": 9.5,
                         "axes.spines.right": False, "axes.spines.top": False, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": "#8397a5", "axes.linewidth": .6,
                         "xtick.color": INK, "ytick.color": INK, "axes.axisbelow": True}):
        test_accuracy()
        learning_curves()
        class_recall()
        confusions()
        examples(data)
        mean_maps()
        permutation(data)


if __name__ == "__main__":
    main()
