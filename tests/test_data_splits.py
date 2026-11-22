"""Contract tests for reproducible CIFAR-style splits using synthetic labels.

These tests need NumPy but never download data, import torchvision, or use a GPU.
Run from the project root with ``python -m unittest discover -s tests -v``.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.splits import make_splits, stable_index_hash, validate_splits


class DataSplitTests(unittest.TestCase):
    """Check membership and reproducibility independently of CIFAR files."""

    def setUp(self) -> None:
        # 22 per class minus 2 validation leaves exactly 20 train per class.
        # Fractions 10%, 50%, 100% then select 2, 10, 20 per class.
        self.labels = np.repeat(np.arange(10, dtype=np.int64), 22)
        self.options = {
            "val_per_class": 2,
            "split_seed": 42,
            "data_seeds": (0, 1, 2),
            "fractions": (0.1, 0.5, 1.0),
        }
        self.splits = make_splits(self.labels, **self.options)

    def assert_balanced(self, indices: np.ndarray, expected_per_class: int) -> None:
        counts = np.bincount(self.labels[indices], minlength=10)
        np.testing.assert_array_equal(counts, np.full(10, expected_per_class))

    def test_train_and_validation_partition_every_original_index(self) -> None:
        pool = self.splits["train_pool"]
        validation = self.splits["validation"]
        self.assertEqual(pool.dtype, np.dtype("int64"))
        self.assertEqual(validation.dtype, np.dtype("int64"))
        self.assertEqual(pool.ndim, 1)
        self.assertEqual(validation.ndim, 1)
        self.assertEqual(len(pool), 200)
        self.assertEqual(len(validation), 20)
        self.assertEqual(len(set(pool.tolist())), len(pool))
        self.assertEqual(len(set(validation.tolist())), len(validation))
        self.assertFalse(set(pool.tolist()) & set(validation.tolist()))
        np.testing.assert_array_equal(
            np.sort(np.concatenate((pool, validation))),
            np.arange(len(self.labels)),
        )
        self.assert_balanced(pool, 20)
        self.assert_balanced(validation, 2)

    def test_each_subset_is_balanced_unique_and_inside_train_pool(self) -> None:
        pool = set(self.splits["train_pool"].tolist())
        expected_sizes = {10: (20, 2), 50: (100, 10), 100: (200, 20)}
        self.assertEqual(len(self.splits["subsets"]), 9)
        for seed in (0, 1, 2):
            for percentage, (size, per_class) in expected_sizes.items():
                key = f"seed_{seed}_p{percentage}"
                with self.subTest(key=key):
                    indices = self.splits["subsets"][key]
                    self.assertEqual(indices.dtype, np.dtype("int64"))
                    self.assertEqual(indices.ndim, 1)
                    self.assertEqual(len(indices), size)
                    self.assertEqual(len(set(indices.tolist())), size)
                    self.assertTrue(set(indices.tolist()) <= pool)
                    self.assert_balanced(indices, per_class)

    def test_subsets_are_nested_within_each_data_seed(self) -> None:
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                small, medium, full = (
                    set(self.splits["subsets"][f"seed_{seed}_p{p}"].tolist())
                    for p in (10, 50, 100)
                )
                self.assertTrue(small < medium < full)

    def test_full_fraction_has_same_membership_for_all_seeds(self) -> None:
        expected = np.sort(self.splits["train_pool"])
        for seed in (0, 1, 2):
            np.testing.assert_array_equal(
                np.sort(self.splits["subsets"][f"seed_{seed}_p100"]), expected
            )

    def test_same_inputs_reproduce_the_exact_index_order(self) -> None:
        repeated = make_splits(self.labels.copy(), **self.options)
        for key in ("train_pool", "validation"):
            np.testing.assert_array_equal(self.splits[key], repeated[key])
        self.assertEqual(self.splits["subsets"].keys(), repeated["subsets"].keys())
        for key in self.splits["subsets"]:
            np.testing.assert_array_equal(
                self.splits["subsets"][key], repeated["subsets"][key]
            )

    def test_validation_is_independent_of_data_seed_selection(self) -> None:
        changed = make_splits(
            self.labels, **{**self.options, "data_seeds": (7, 8)}
        )
        np.testing.assert_array_equal(
            self.splits["validation"], changed["validation"]
        )
        np.testing.assert_array_equal(
            self.splits["train_pool"], changed["train_pool"]
        )

    def test_changing_split_seed_changes_validation_membership(self) -> None:
        changed = make_splits(
            self.labels, **{**self.options, "split_seed": 43}
        )
        self.assertNotEqual(
            set(self.splits["validation"].tolist()),
            set(changed["validation"].tolist()),
        )

    def test_different_data_seeds_sample_different_partial_sets(self) -> None:
        self.assertNotEqual(
            set(self.splits["subsets"]["seed_0_p50"].tolist()),
            set(self.splits["subsets"]["seed_1_p50"].tolist()),
        )

    def test_validate_accepts_a_valid_partition(self) -> None:
        summary = validate_splits(self.labels, self.splits)
        self.assertIsInstance(summary, dict)

    def test_validator_rejects_overlap_between_pool_and_validation(self) -> None:
        corrupted = deepcopy(self.splits)
        corrupted["validation"][0] = corrupted["train_pool"][0]
        with self.assertRaises(ValueError):
            validate_splits(self.labels, corrupted)

    def test_validator_rejects_missing_pool_member(self) -> None:
        corrupted = deepcopy(self.splits)
        corrupted["train_pool"] = corrupted["train_pool"][:-1]
        with self.assertRaises(ValueError):
            validate_splits(self.labels, corrupted)

    def test_validator_rejects_a_validation_image_in_subset(self) -> None:
        corrupted = deepcopy(self.splits)
        corrupted["subsets"]["seed_0_p10"][0] = corrupted["validation"][0]
        with self.assertRaises(ValueError):
            validate_splits(self.labels, corrupted)

    def test_validator_rejects_duplicate_subset_index(self) -> None:
        corrupted = deepcopy(self.splits)
        indices = corrupted["subsets"]["seed_0_p50"]
        indices[1] = indices[0]
        with self.assertRaises(ValueError):
            validate_splits(self.labels, corrupted)

    def test_validator_rejects_missing_subset_member(self) -> None:
        corrupted = deepcopy(self.splits)
        corrupted["subsets"]["seed_0_p50"] = corrupted["subsets"][
            "seed_0_p50"
        ][:-1]
        with self.assertRaises(ValueError):
            validate_splits(self.labels, corrupted)

    def test_validator_rejects_index_outside_original_dataset(self) -> None:
        corrupted = deepcopy(self.splits)
        corrupted["subsets"]["seed_0_p10"][0] = len(self.labels)
        with self.assertRaises(ValueError):
            validate_splits(self.labels, corrupted)

    def test_invalid_labels_are_rejected(self) -> None:
        cases = [
            np.array([], dtype=np.int64),
            np.array([[0, 1], [2, 3]], dtype=np.int64),
            np.array([0.0, 1.5, 2.0]),
            np.array(["cat", "dog"]),
        ]
        for labels in cases:
            with self.subTest(labels=repr(labels)):
                with self.assertRaises(ValueError):
                    make_splits(labels, **self.options)

    def test_invalid_validation_sizes_are_rejected(self) -> None:
        for size in (-1, 22, 23):
            with self.subTest(val_per_class=size):
                with self.assertRaises(ValueError):
                    make_splits(
                        self.labels, **{**self.options, "val_per_class": size}
                    )

    def test_invalid_fraction_values_are_rejected(self) -> None:
        for fractions in ((0.0,), (-0.1,), (1.1,), (float("nan"),)):
            with self.subTest(fractions=fractions):
                with self.assertRaises(ValueError):
                    make_splits(
                        self.labels, **{**self.options, "fractions": fractions}
                    )

    def test_fraction_with_noninteger_per_class_count_is_rejected(self) -> None:
        # 20 train images/class * 0.13 = 2.6: never silently round this count.
        with self.assertRaises(ValueError):
            make_splits(self.labels, **{**self.options, "fractions": (0.13, 1.0)})

    def test_duplicate_data_seeds_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_splits(self.labels, **{**self.options, "data_seeds": (0, 0)})


class StableIndexHashTests(unittest.TestCase):
    def test_hash_is_sha256_of_little_endian_int64_index_bytes(self) -> None:
        indices = np.array([0, 9, 123, 9999], dtype="<i8")
        expected = hashlib.sha256(indices.tobytes(order="C")).hexdigest()
        self.assertEqual(stable_index_hash(indices), expected)
        self.assertEqual(len(expected), 64)

    def test_dtype_and_endianness_do_not_change_hash(self) -> None:
        indices = np.array([1, 8, 42], dtype=np.int32)
        expected = stable_index_hash(indices)
        self.assertEqual(stable_index_hash(indices.astype(np.int64)), expected)
        self.assertEqual(stable_index_hash(indices.astype(">i8")), expected)

    def test_hash_detects_index_value_and_order_changes(self) -> None:
        original = stable_index_hash(np.array([1, 2, 3]))
        self.assertNotEqual(original, stable_index_hash(np.array([1, 2, 4])))
        self.assertNotEqual(original, stable_index_hash(np.array([3, 2, 1])))


if __name__ == "__main__":
    unittest.main()
