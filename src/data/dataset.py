"""ECG dataset wrappers, VitalDB .npz loader, and leakage-safe patient-disjoint splits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset


DEFAULT_CLASS_NAMES: List[str] = [
    "Normal_Sinus",
    "Atrial_Fibrillation",
    "AV_Block",
    "Sinus_Dysfunction",
    "Ectopy_Tachy",
]


class ECGWindowDataset(Dataset):
    """PyTorch Dataset for fixed-length single-lead ECG windows."""

    def __init__(
        self,
        signals: np.ndarray,
        labels: np.ndarray,
        case_ids: Sequence[Any],
        normalize: bool = True,
    ) -> None:
        sig = np.asarray(signals, dtype=np.float32)
        if sig.ndim == 2:
            sig = sig[:, np.newaxis, :]  # (N, 1, L)
        elif sig.ndim != 3:
            raise ValueError(f"Expected signals of shape (N, L) or (N, C, L), got {sig.shape}.")

        if normalize:
            mean = sig.mean(axis=-1, keepdims=True)
            std = sig.std(axis=-1, keepdims=True)
            sig = (sig - mean) / (std + 1e-6)

        lbl = np.asarray(labels, dtype=np.int64)
        cids = np.asarray(case_ids)
        if not (len(sig) == len(lbl) == len(cids)):
            raise ValueError("signals, labels, and case_ids must have identical length.")

        self.signals = torch.from_numpy(sig)
        self.labels = torch.from_numpy(lbl)
        self.case_ids = cids

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        cid = self.case_ids[idx]
        if isinstance(cid, np.generic):
            cid = cid.item()
        return self.signals[idx], self.labels[idx], cid


def make_patient_disjoint_splits(
    case_ids: Sequence[Any],
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Split window indices into strictly patient-disjoint train/val/test partitions."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    case_arr = np.asarray(case_ids)
    label_arr = np.asarray(labels, dtype=np.int64)
    unique_cases = np.unique(case_arr)
    if len(unique_cases) < 3:
        raise ValueError("Need at least 3 distinct patients (case_ids) for train/val/test split.")

    # Assign each patient their most frequent rhythm label for approximate stratification
    case_majority_labels = np.array(
        [np.bincount(label_arr[case_arr == cid]).argmax() for cid in unique_cases],
        dtype=np.int64,
    )

    rng = np.random.default_rng(seed)
    can_stratify_first = np.min(np.bincount(case_majority_labels)) >= 2
    if can_stratify_first:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
        train_c_idx, temp_c_idx = next(sss1.split(unique_cases, case_majority_labels))
    else:
        perm = rng.permutation(len(unique_cases))
        n_train = max(1, int(round(train_ratio * len(unique_cases))))
        train_c_idx, temp_c_idx = perm[:n_train], perm[n_train:]

    temp_cases = unique_cases[temp_c_idx]
    temp_labels = case_majority_labels[temp_c_idx]
    rel_test = test_ratio / (val_ratio + test_ratio)

    can_stratify_second = len(temp_cases) >= 2 and np.min(np.bincount(temp_labels)) >= 2 and len(np.unique(temp_labels)) > 1
    if can_stratify_second:
        try:
            sss2 = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed + 1)
            val_sub, test_sub = next(sss2.split(temp_cases, temp_labels))
        except ValueError:
            perm_t = rng.permutation(len(temp_cases))
            n_val = max(1, int(round((1.0 - rel_test) * len(temp_cases))))
            val_sub, test_sub = perm_t[:n_val], perm_t[n_val:]
    else:
        perm_t = rng.permutation(len(temp_cases))
        n_val = max(1, int(round((1.0 - rel_test) * len(temp_cases))))
        val_sub, test_sub = perm_t[:n_val], perm_t[n_val:]

    train_cases = set(unique_cases[train_c_idx].tolist())
    val_cases = set(temp_cases[val_sub].tolist())
    test_cases = set(temp_cases[test_sub].tolist())

    assert train_cases.isdisjoint(val_cases), "Patient leakage detected between train and val!"
    assert train_cases.isdisjoint(test_cases), "Patient leakage detected between train and test!"
    assert val_cases.isdisjoint(test_cases), "Patient leakage detected between val and test!"

    train_idx = np.where(np.isin(case_arr, list(train_cases)))[0]
    val_idx = np.where(np.isin(case_arr, list(val_cases)))[0]
    test_idx = np.where(np.isin(case_arr, list(test_cases)))[0]

    return {"train": train_idx, "val": val_idx, "test": test_idx}


def load_npz_dataset(
    npz_path: str | Path,
    splits_json: Optional[str | Path] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load preprocessed VitalDB ECG windows (.npz) and patient-disjoint split indices."""
    data = np.load(npz_path, allow_pickle=True)
    signals = data["signals"]
    labels = data["labels"].astype(np.int64)
    case_ids = data["case_ids"]
    class_names = (
        [str(x) for x in data["class_names"].tolist()]
        if "class_names" in data
        else [f"Class_{i}" for i in range(int(labels.max()) + 1)]
    )

    if splits_json is not None:
        with open(splits_json, "r", encoding="utf-8") as f:
            split_obj = json.load(f)
        splits = {
            "train": np.asarray(split_obj["train"], dtype=np.int64),
            "val": np.asarray(split_obj["val"], dtype=np.int64),
            "test": np.asarray(split_obj["test"], dtype=np.int64),
        }
    elif all(k in data for k in ("train_idx", "val_idx", "test_idx")):
        splits = {
            "train": data["train_idx"].astype(np.int64),
            "val": data["val_idx"].astype(np.int64),
            "test": data["test_idx"].astype(np.int64),
        }
    else:
        splits = make_patient_disjoint_splits(case_ids, labels, seed=seed)

    # Verify zero patient overlap even when external split manifests are supplied
    tr_cases = set(np.asarray(case_ids)[splits["train"]].tolist())
    va_cases = set(np.asarray(case_ids)[splits["val"]].tolist())
    te_cases = set(np.asarray(case_ids)[splits["test"]].tolist())
    if not (tr_cases.isdisjoint(va_cases) and tr_cases.isdisjoint(te_cases) and va_cases.isdisjoint(te_cases)):
        raise ValueError("Supplied splits violate patient-disjointness (overlapping case_ids).")

    return {
        "signals": signals,
        "labels": labels,
        "case_ids": case_ids,
        "class_names": class_names,
        "splits": splits,
    }


def generate_synthetic_ecg_dataset(
    n_cases: int = 45,
    windows_per_case: int = 5,
    seq_len: int = 5000,
    fs: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate imbalanced patient-grouped synthetic ECG-like signals for offline tests."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, seq_len / fs, seq_len, endpoint=False, dtype=np.float32)

    # Imbalanced class distribution (roughly mimicking real clinical prevalence)
    class_probs = np.array([0.46, 0.22, 0.14, 0.10, 0.08])
    signals: List[np.ndarray] = []
    labels: List[int] = []
    case_ids: List[int] = []

    for cid in range(1, n_cases + 1):
        patient_hr_offset = rng.uniform(-0.15, 0.15)
        patient_amp = rng.uniform(0.8, 1.25)
        primary_cls = int(rng.choice(len(DEFAULT_CLASS_NAMES), p=class_probs))

        for _ in range(windows_per_case):
            cls = primary_cls if rng.random() < 0.8 else int(rng.choice(len(DEFAULT_CLASS_NAMES), p=class_probs))
            if cls == 0:  # Normal Sinus: regular sharp QRS + P wave
                freq = 1.2 + patient_hr_offset
                wave = np.sin(2 * np.pi * freq * t) + 0.6 * np.exp(-((np.sin(np.pi * freq * t)) ** 2) * 40.0)
            elif cls == 1:  # Atrial Fibrillation: irregular beat timing + baseline fibrillatory ripple
                phase_mod = 0.25 * np.sin(2 * np.pi * 0.37 * t + rng.uniform(0, 2 * np.pi))
                freq = 1.65 + patient_hr_offset
                wave = np.sin(2 * np.pi * freq * t + phase_mod * 6.0) + 0.25 * np.sin(2 * np.pi * 7.5 * t)
            elif cls == 2:  # AV Block: slower ventricular rate + extra P-wave humps
                freq = 0.72 + patient_hr_offset * 0.5
                wave = 1.1 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2.1 * freq * t)
            elif cls == 3:  # Sinus Dysfunction: slow sinus with pauses
                freq = 0.85 + patient_hr_offset * 0.5
                envelope = 0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 0.2 * t))
                wave = envelope * np.sin(2 * np.pi * freq * t)
            else:  # Ectopy / Tachycardia: faster bursts + higher harmonics
                freq = 2.3 + patient_hr_offset
                wave = 0.8 * np.sin(2 * np.pi * freq * t) + 0.45 * np.cos(2 * np.pi * 2.0 * freq * t)

            noise = rng.normal(0.0, 0.15, size=seq_len).astype(np.float32)
            signals.append((patient_amp * wave + noise).astype(np.float32))
            labels.append(cls)
            case_ids.append(cid)

    signals_arr = np.stack(signals, axis=0)
    labels_arr = np.asarray(labels, dtype=np.int64)
    case_ids_arr = np.asarray(case_ids, dtype=np.int64)
    splits = make_patient_disjoint_splits(case_ids_arr, labels_arr, seed=seed)

    return {
        "signals": signals_arr,
        "labels": labels_arr,
        "case_ids": case_ids_arr,
        "class_names": list(DEFAULT_CLASS_NAMES),
        "splits": splits,
    }
