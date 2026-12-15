"""Check the numerical columns in the final LaTeX source without compiling a PDF."""

import csv
from pathlib import Path
import re
import unittest

REPORTS = Path(__file__).resolve().parents[1] / "reports"
PAPER = REPORTS / "final/Nhom15_DeTai03.tex"


def read_rows(name):
    with (REPORTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def table_rows(label):
    text = PAPER.read_text(encoding="utf-8")
    prefix, found, _ = text.partition(r"\label{tab:" + label + "}")
    if not found:
        raise AssertionError(f"Missing table {label}")
    table = prefix.rsplit(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    percent = None
    for line in table.split(r"\midrule", 1)[1].splitlines():
        if "&" not in line:
            continue
        data, model, *cells = [part.strip() for part in line.split("&")]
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
