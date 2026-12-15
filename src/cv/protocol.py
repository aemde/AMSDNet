"""Nested five-fold DRIVE CV, strictly within official training cohort (IDs 21–40)."""
from __future__ import annotations
import hashlib
import json
import random
from pathlib import Path

from src.data import RetinalVesselDataset


def make_folds(ids, split_seed=3407, k=5, inner_count=4):
    ids = sorted({str(x) for x in ids}, key=lambda v: int(v))
    if len(ids) != 20 or set(map(int, ids)) != set(range(21, 41)):
        raise ValueError("CV requires exact DRIVE training IDs 21..40; official test IDs 01..20 forbidden")
    if k != 5 or not (1 <= inner_count <= 15):
        raise ValueError("DRIVE pilot requires five folds and 1..15 inner-val cases")
    shuffled = ids.copy()
    random.Random(split_seed).shuffle(shuffled)
    outer_folds = [sorted(shuffled[j::k], key=int) for j in range(k)]
    records = []
    for f in range(k):
        outer = outer_folds[f]
        rem = sorted(set(ids) - set(outer), key=int)
        local = rem.copy()
        random.Random(split_seed + 1009 * (f + 1)).shuffle(local)
        inner = sorted(local[:inner_count], key=int)
        train = sorted(local[inner_count:], key=int)
        assert len(outer) == 4 and len(train) + len(inner) == 16
        assert not (set(train) & set(inner) or set(train) & set(outer) or set(inner) & set(outer))
        records.append({"fold": f + 1, "train_ids": train, "inner_val_ids": inner, "outer_test_ids": outer})
    if sorted([x for r in records for x in r["outer_test_ids"]], key=int) != ids:
        raise AssertionError("Every official training image must appear exactly once in outer tests")
    return records


def fold_sha256(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


def official_training_samples(root, seed=3407, input_size=(608, 608)):
    # Legacy constructor independently partitions 16/4. Recombine ONLY its
    # official training cohort; never collect from the canonical test folder.
    args = dict(data_root=str(root), dataset_name="DRIVE", input_size=input_size,
                crop_size=None, augment=False, seed=seed, require_fov=True)
    t = RetinalVesselDataset(split="train", **args)
    v = RetinalVesselDataset(split="val", **args)
    samples = t.samples + v.samples
    by_id = {str(int(x["id"].split("_")[0])): x for x in samples}
    if len(by_id) != 20 or set(map(int, by_id)) != set(range(21, 41)):
        raise ValueError("Official training image cohort incomplete/mismatched; abort")
    return by_id


def cv_dataset(root, selected_ids, role, all_samples, data_seed, patches_per_image=8,
               size=(608, 608), crop=288):
    if role not in {"train", "inner_val", "outer_test"}:
        raise ValueError(role)
    # 'val' reads images only from official training cohort (canonical training/).
    # Overwrite samples immediately with explicit CV subset, never with official test.
    ds = RetinalVesselDataset(data_root=str(root), dataset_name="DRIVE",
         split="train" if role == "train" else "val", input_size=size,
         crop_size=crop if role == "train" else None, augment=(role == "train"),
         seed=3407, patches_per_image=patches_per_image if role == "train" else 1,
         require_fov=True, deterministic_sampling=(role == "train"), data_seed=data_seed)
    ds.samples = [all_samples[str(int(s))] for s in sorted(selected_ids, key=int)]
    if len(ds.samples) != len(selected_ids):
        raise AssertionError("Dataset selection count mismatch")
    return ds
