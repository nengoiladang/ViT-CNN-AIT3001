"""Render the measured stage 5 statistics and attention tensors."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np


MODEL_STYLES = (("resnet", "ResNet-20", "#166887"), ("vit", "ViT", "#B44827"))


def plot_confusions(matrices, classes, output):
    for percent in (10, 50, 100):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.3), layout="constrained")
        for axis, (model, label, _) in zip(axes, MODEL_STYLES):
            count = sum(matrices[(model, percent, seed)] for seed in (0, 1, 2))
            rates = 100 * count / count.sum(axis=1, keepdims=True)
            heatmap = axis.imshow(rates, vmin=0, vmax=100, cmap="Blues")
            for i, j in np.ndindex(rates.shape):
                axis.text(j, i, f"{rates[i, j]:.1f}", ha="center", va="center", fontsize=8,
                          color="white" if rates[i, j] > 50 else "#17324D")
            axis.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
            axis.set_yticks(range(len(classes)), classes)
            axis.set_xlabel("Nhãn dự đoán")
            axis.set_ylabel("Nhãn thật")
            axis.set_title(label, fontsize=14)
        fig.colorbar(heatmap, ax=axes, label="Tỷ lệ trong mỗi lớp thật (%)", shrink=0.8)
        fig.suptitle(f"CIFAR-10 test · {percent}% dữ liệu train\n"
                     "Gộp 3 seed · 3.000 lượt dự đoán mỗi lớp", fontsize=15)
        fig.savefig(output / f"confusion_{percent}.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)


def plot_comparisons(class_rows, gaps, classes, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=True, layout="constrained")
    for axis, percent in zip(axes, (10, 50, 100)):
        for model, label, color in MODEL_STYLES:
            group = [next(r for r in class_rows if r["model"] == model and r["train_percent"] == percent
                          and r["class"] == name) for name in classes]
            axis.errorbar(range(len(classes)), [r["recall_mean_pct"] for r in group],
                          yerr=[r["recall_sd_pp"] for r in group], color=color, marker="o",
                          markersize=4, capsize=3, linewidth=1.5, linestyle="none", label=label)
        axis.set_xticks(range(len(classes)), classes, rotation=60, ha="right")
        axis.set_ylim(-5, 105)
        axis.set_yticks(range(0, 101, 20))
        axis.grid(axis="y", alpha=0.25)
        axis.set_title(f"{percent}% dữ liệu train")
    axes[0].set_ylabel("Recall trên test (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Recall theo lớp · Trung bình ± SD mẫu qua 3 seed", fontsize=15)
    fig.savefig(output / "class_recall.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.9), sharex=True, layout="constrained")
    for model, label, color in MODEL_STYLES:
        group = [next(r for r in gaps if r["model"] == model and r["train_percent"] == p) for p in (10, 50, 100)]
        for field, linestyle, split in (("train_eval_accuracy_pct", "--", "train"),
                                        ("validation_eval_accuracy_pct", "-", "validation")):
            axes[0].plot((10, 50, 100), [r[field + "_mean"] for r in group],
                         color=color, linestyle=linestyle, marker="o", label=f"{label} · {split}")
        axes[1].errorbar((10, 50, 100), [r["accuracy_gap_pp_mean"] for r in group],
                         yerr=[r["accuracy_gap_pp_sd"] for r in group], color=color, marker="o", capsize=4, label=label)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].set_ylabel("Train trừ validation (điểm phần trăm)")
    axes[1].axhline(0, color="#66717C", linewidth=0.8)
    for axis in axes:
        axis.set_xticks((10, 50, 100), ("10%", "50%", "100%"))
        axis.set_xlabel("Dữ liệu train")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, fontsize=9)
    fig.suptitle("Cùng checkpoint · Eval mode · Chuẩn hóa cố định\n"
                 "Trung bình qua 3 seed · Thanh sai số ± SD mẫu", fontsize=14)
    fig.savefig(output / "generalization_gap.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def plot_attention(records, direct, rollout, data, output):
    norms = [Normalize(0, float(100 * weights.max())) for weights in (direct, rollout)]
    for correct, filename, title in ((True, "attention_correct.png", "ViT dự đoán đúng"),
                                      (False, "attention_errors.png", "ViT dự đoán sai")):
        selected = [record for record in records if record["vit_correct"] == correct]
        fig, axes = plt.subplots(5, 6, figsize=(15, 13))
        for item, record in enumerate(selected):
            row, block = divmod(item, 2)
            panels = axes[row, block * 3:block * 3 + 3]
            raw = np.asarray(data.test_raw[record["test_index"]][0])
            index = record["array_index"]
            panels[0].imshow(raw, interpolation="nearest")
            panels[0].set_title(f"{record['image_id']} · {record['true_class']}\n"
                                f"ViT {record['vit_prediction']} ({record['vit_confidence_pct']:.1f}%)\n"
                                f"CNN {record['resnet_prediction']} ({record['resnet_confidence_pct']:.1f}%)", fontsize=8)
            panels[1].imshow(100 * direct[index], cmap="magma", norm=norms[0], interpolation="nearest")
            panels[1].set_title("[CLS] tầng cuối · 8×8 patch", fontsize=9)
            panels[2].imshow(raw, interpolation="nearest")
            enlarged = np.repeat(np.repeat(rollout[index], 4, axis=0), 4, axis=1)
            panels[2].imshow(100 * enlarged, cmap="magma", norm=norms[1], interpolation="nearest", alpha=0.6)
            panels[2].set_title("Rollout qua 4 tầng", fontsize=9)
            for axis in panels:
                axis.set_xticks([])
                axis.set_yticks([])
        fig.suptitle(f"{title} · 100% dữ liệu · Seed 0", fontsize=17, y=0.985)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.10, top=0.91, hspace=0.58, wspace=0.14)
        for x, norm, label in zip((0.13, 0.59), norms, ("[CLS] tầng cuối", "Rollout")):
            color_axis = fig.add_axes([x, 0.045, 0.28, 0.012])
            fig.colorbar(ScalarMappable(norm=norm, cmap="magma"), cax=color_axis, orientation="horizontal",
                         label=f"{label} · Trọng số sau chuẩn hóa trên 64 patch (%)")
        fig.text(0.5, 0.075, "Ảnh đầu tiên theo ID của mỗi lớp và kết quả dự đoán · Mỗi phương pháp dùng chung thang màu cho 20 ảnh",
                 ha="center", fontsize=10)
        fig.savefig(output / filename, dpi=160, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
