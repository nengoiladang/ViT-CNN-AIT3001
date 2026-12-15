"""Protect the duration control and prevent future epochs leaking into prefix scores."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import unittest


SPEC = importlib.util.spec_from_file_location(
    "accuracy_audit_runner", Path(__file__).resolve().parents[1] / "kaggle/train_accuracy_audit.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class DurationControlTests(unittest.TestCase):
    def test_plan_preserves_frozen_architectures_and_optimizers(self):
        models = {"resnet": {"model": {"width": 14}, "sgd": {"lr": 0.05}},
                  "vit": {"model": {"patch_size": 4}, "adamw": {"lr": 0.001, "weight_decay": 0.05}}}
        before = deepcopy(models)
        plan = AUDIT.build_plan(models, 30, [0.1, 1.0], [0])
        self.assertEqual(len(plan), 4)
        for _, model, config in plan:
            self.assertEqual({k: config[k] for k in models[model]}, models[model])
            self.assertEqual((config["epochs"], config["data_seed"], config["train_seed"]), (30, 0, 0))
        plan[0][2]["model"]["width"] = 99
        self.assertEqual(models, before)

    def test_prefix_cannot_use_later_best_epoch_and_keeps_first_tie(self):
        scores = [0.2, 0.3, 0.3, 0.25, 0.28, 0.29, 0.9]
        history = [{"epoch": i, "val_accuracy": score, "val_loss": 2 - score,
                    "train_accuracy": score, "optimizer_steps": i * 71}
                   for i, score in enumerate(scores, start=1)]
        short, extended = AUDIT.summarize_prefixes(history, [6, 7])
        self.assertEqual((short["best_epoch"], short["best_validation_pct"]), (2, 30.0))
        self.assertEqual((extended["best_epoch"], extended["best_validation_pct"]), (7, 90.0))

    def test_invalid_control_matrix_is_rejected(self):
        models = {"resnet": {}, "vit": {}}
        for epochs, fractions, seeds in ((5, [0.1], [0]), (30, [0.2], [0]),
                                         (30, [0.1], [3]), (30, [0.1], [0, 0])):
            with self.subTest(epochs=epochs, fractions=fractions, seeds=seeds):
                with self.assertRaises(ValueError):
                    AUDIT.build_plan(models, epochs, fractions, seeds)

    def test_missing_epoch_is_rejected(self):
        with self.assertRaises(ValueError):
            AUDIT.summarize_prefixes([{"epoch": 1}, {"epoch": 3}], [1])


if __name__ == "__main__":
    unittest.main()
