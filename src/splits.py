"""Deterministic, stratified nested subsets; no PyTorch/download dependency."""
from __future__ import annotations

import hashlib
from numbers import Integral
import numpy as np


def _labels(labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not labels.size or labels.dtype.kind not in "iu":
        raise ValueError("labels must be a nonempty 1D integer array")
    return labels


def stable_index_hash(indices):
    """Hash the ordered integer list in a portable little-endian representation."""
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("indices must be a 1D integer array")
    return hashlib.sha256(indices.astype("<i8", copy=False).tobytes()).hexdigest()


def subset_key(data_seed, fraction):
    percent = fraction * 100
    if not np.isclose(percent, round(percent)):
        raise ValueError("fractions must represent whole percentages")
    return f"seed_{data_seed}_p{round(percent)}"


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("seeds must be nonnegative integers")
    return int(value)


def make_splits(labels, val_per_class=500, split_seed=42,
                data_seeds=(0, 1, 2), fractions=(0.1, 0.5, 1.0)):
    labels = _labels(labels)
    if isinstance(val_per_class, bool) or not isinstance(val_per_class, Integral) or val_per_class <= 0:
        raise ValueError("val_per_class must be a positive integer")
    split_seed = _seed(split_seed)
    seeds = [_seed(s) for s in data_seeds]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("data_seeds must be nonempty and unique")
    fractions = [float(f) for f in fractions]
    if (not fractions or any(not np.isfinite(f) or not 0 < f <= 1 for f in fractions)
            or len(set(fractions)) != len(fractions)):
        raise ValueError("fractions must be unique and in (0, 1]")
    fractions = sorted(fractions)
    for f in fractions:
        subset_key(0, f)
    split_rng = np.random.default_rng(split_seed)
    val, pool_by_class = [], []
    for cls in np.unique(labels):
        indices = split_rng.permutation(np.flatnonzero(labels == cls))
        if len(indices) <= val_per_class:
            raise ValueError("validation must leave training samples in every class")
        val.append(indices[:val_per_class])
        pool_by_class.append(np.sort(indices[val_per_class:]))
    pool = np.sort(np.concatenate(pool_by_class)).astype(np.int64)
    subsets = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        permutations = [rng.permutation(p) for p in pool_by_class]
        for fraction in fractions:
            selected = []
            for indices in permutations:
                count = len(indices) * fraction
                if not np.isclose(count, round(count), rtol=0, atol=1e-8) or round(count) < 1:
                    raise ValueError("fraction must yield a positive integer sample count per class")
                selected.append(indices[:round(count)])
            subsets[subset_key(seed, fraction)] = np.sort(np.concatenate(selected)).astype(np.int64)
    result = {
        "train_pool": pool,
        "validation": np.sort(np.concatenate(val)).astype(np.int64),
        "subsets": subsets,
        "config": {"val_per_class": int(val_per_class), "split_seed": split_seed,
                   "data_seeds": seeds, "fractions": fractions},
    }
    validate_splits(labels, result)
    return result


def validate_splits(labels, split_dict):
    """Check actual membership/counts, not just totals or recorded checksums."""
    labels = _labels(labels)
    config = split_dict["config"]
    classes = np.unique(labels)
    def checked(name, arr):
        arr = np.asarray(arr)
        if arr.ndim != 1 or arr.dtype.kind not in "iu" or not len(arr):
            raise ValueError(f"{name}: expected a nonempty 1D integer array")
        if arr.min() < 0 or arr.max() >= len(labels) or len(np.unique(arr)) != len(arr):
            raise ValueError(f"{name}: out-of-range or duplicate indices")
        return arr
    pool = checked("train_pool", split_dict["train_pool"])
    val = checked("validation", split_dict["validation"])
    if len(np.intersect1d(pool, val)) or not np.array_equal(np.sort(np.r_[pool, val]), np.arange(len(labels))):
        raise ValueError("train_pool and validation must partition the original training set")
    for cls in classes:
        if np.count_nonzero(labels[val] == cls) != config["val_per_class"]:
            raise ValueError("validation is not stratified as configured")
    arrays = {"train_pool": pool, "validation": val}
    expected_keys = {subset_key(s, f) for s in config["data_seeds"] for f in config["fractions"]}
    if set(split_dict["subsets"]) != expected_keys:
        raise ValueError("missing or unexpected subset keys")
    for seed in config["data_seeds"]:
        previous = np.array([], dtype=np.int64)
        for fraction in sorted(config["fractions"]):
            key = subset_key(seed, fraction)
            arr = checked(key, split_dict["subsets"][key])
            if not np.isin(arr, pool).all() or not np.isin(previous, arr).all():
                raise ValueError(f"{key}: subset outside train_pool or not nested")
            for cls in classes:
                expected = np.count_nonzero(labels[pool] == cls) * fraction
                if not np.isclose(expected, round(expected), rtol=0, atol=1e-8) or np.count_nonzero(labels[arr] == cls) != round(expected):
                    raise ValueError(f"{key}: incorrect per-class sample count")
            arrays[key] = arr
            previous = arr
    return {
        "valid": True,
        "index_namespace": "Original torchvision CIFAR10(train=True) indices, 0-based",
        "checks": ["partition", "bounds", "uniqueness", "stratification", "nested_subsets"],
        "splits": {name: {"count": len(arr), "sha256": stable_index_hash(arr),
                           "per_class": {str(int(c)): int(np.count_nonzero(labels[arr] == c)) for c in classes}}
                   for name, arr in arrays.items()},
    }
