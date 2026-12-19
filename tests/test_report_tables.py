"""Check the numerical columns in the final LaTeX source without compiling a PDF."""

import csv
import json
from pathlib import Path
import re
import unittest

REPORTS = Path(__file__).resolve().parents[1] / "reports"
PAPER = REPORTS / "final/Nhom15_DeTai03.tex"


def read_rows(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def table_cells(label):
    text = PAPER.read_text(encoding="utf-8")
    prefix, found, _ = text.partition(r"\label{tab:" + label + "}")
    if not found:
        raise AssertionError(f"Missing table {label}")
    table = prefix.rsplit(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    for line in table.split(r"\midrule", 1)[1].splitlines():
        if "&" in line:
            yield [part.strip() for part in line.split(r"\\", 1)[0].split("&")]


def table_rows(label):
    percent = None
    for data, model, *cells in table_cells(label):
        if data:
            percent = int(data.removesuffix(r"\%"))
        model = {"ResNet-20": "resnet", "ViT": "vit"}[model]
        values = re.findall(r"\d+,\d+", " ".join(cells).replace("{,}", ","))
        yield (model, percent), [value.replace(",", ".") for value in values]


@unittest.skipUnless(PAPER.is_file(), "Kaggle's training bundle omits the final paper")
class ReportTables(unittest.TestCase):
    def test_main_test_and_validation_columns(self):
        columns = ("test_accuracy_mean_pct", "test_accuracy_sd_pp",
                   "validation_accuracy_mean_pct", "mean_train_seconds")
        expected = {}
        runs = read_rows("stage4-kaggle/main_runs.csv")
        for row in read_rows("stage4-kaggle/main_summary.csv"):
            key = row["model"], int(row["train_percent"])
            paired = sorted((r for r in runs if (r["model"], int(r["train_percent"])) == key),
                            key=lambda r: int(r["seed"]))
            values = [r["test_accuracy_pct"] for r in paired] + [row[k] for k in columns]
            expected[key] = [f"{float(v):.2f}" for v in values]
        self.assertEqual(len(expected), 6)
        self.assertEqual(dict(table_rows("main")), expected)

    def test_duration_table_uses_best_validation_within_each_prefix(self):
        curves = read_rows("supplementary/learning_curves.csv")
        expected = {}
        for model in ("resnet", "vit"):
            for pct in (10, 100):
                run = [r for r in curves if r["run"] == f"{model}-p{pct}-s0"]
                self.assertEqual([int(r["epoch"]) for r in run], list(range(1, 31)))
                expected[model, pct] = [
                    f"{100 * max(float(r['val_accuracy']) for r in run[:k]):.2f}" for k in (6, 15, 30)
                ]
        self.assertEqual(dict(table_rows("duration")), expected)

    def test_attention_peak_rates_use_each_groups_own_sample_size(self):
        path = REPORTS / "supplementary/attention_by_seed.json"
        stats = json.loads(path.read_text(encoding="utf-8"))
        runs = {r["run"]: r for r in read_rows("stage4-kaggle/main_runs.csv")}
        expected = []
        for seed in ("0", "1", "2"):
            run = runs[f"main/vit-p100-s{seed}"]
            record = stats[seed]
            n, correct = int(run["test_n"]), int(run["test_correct"])
            self.assertEqual(record["checkpoint_sha256"], run["checkpoint_sha256"])
            self.assertEqual((record["test_n"], record["correct"]), (n, correct))
            row = [seed, f"{correct:,}".replace(",", "."), f"{n-correct:,}".replace(",", ".")]
            for method in ("direct", "rollout"):
                counts = record[method]["peak_count_by_row"]
                self.assertEqual(counts["all"], [a + b for a, b in zip(counts["correct"], counts["wrong"])])
                for key, total in (("all", n), ("correct", correct), ("wrong", n - correct)):
                    self.assertEqual(len(counts[key]), 8)
                    self.assertEqual(sum(counts[key]), total)
                    row.append(f"{100 * counts[key][-1] / total:.2f}".replace(".", ","))
                self.assertAlmostEqual(sum(map(sum, record[method]["mean_patch_pct"])), 100, places=5)
            expected.append(row)
        self.assertEqual(list(table_cells("attention")), expected)

    def test_patch_permutation_uses_validation_images(self):
        path = REPORTS / "supplementary/patch_permutation.json"
        experiment = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(sorted(experiment["permutation"]), list(range(64)))
        self.assertEqual(experiment["permutation_seed"], 42)
        scores = {r["run"]: float(r["validation_accuracy_pct"])
                  for r in read_rows("stage4-kaggle/main_runs.csv")}
        for r in read_rows("stage4-kaggle/ablation.csv"):
            scores[r["off_run"]] = float(r["off_validation_pct"])
        expected = []
        for model, name in (("ResNet-20", "main/resnet-p100-s0"), ("ViT có mã", "main/vit-p100-s0"),
                            ("ViT bỏ mã", "ablation/vit-no-pos-p100-s0")):
            run = experiment["validation"][name]
            self.assertEqual(run["n"], 5000)
            self.assertAlmostEqual(100 * run["correct_before"] / run["n"], scores[name])
            values = [f"{100 * run[key] / run['n']:.2f}".replace(".", ",")
                      for key in ("correct_before", "correct_after")]
            expected.append([model, *values, f"{run['changed_predictions']:,}".replace(",", ".")])
        self.assertEqual(list(table_cells("permutation")), expected)
