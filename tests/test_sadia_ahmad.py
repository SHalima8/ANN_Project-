"""Automated unit and integration tests for Sadia Ahmad's CS320 ECG modules."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import ECGWindowDataset, generate_synthetic_ecg_dataset, make_patient_disjoint_splits
from src.evaluation import (
    TemperatureScaler,
    compute_classification_metrics,
    compute_ece,
    patient_bootstrap_ci,
    save_confusion_matrix_plot,
    save_reliability_diagram,
)
from src.losses import FocalLoss, build_loss, compute_class_weights
from src.models import (
    Inception1DCNN,
    VGG1DCNN,
    compare_bottleneck_ops,
    compare_stacked_3x3_vs_large_kernel,
)
from src.models.vgg1d import compute_cumulative_receptive_field


def test_vgg1d_forward_and_receptive_field():
    model = VGG1DCNN(num_classes=5)
    x = torch.randn(4, 1, 5000)
    logits = model(x)
    assert logits.shape == (4, 5)
    loss = logits.sum()
    loss.backward()
    assert model.count_parameters() > 0

    cmp_info = compare_stacked_3x3_vs_large_kernel(channels=32, large_kernel_size=7)
    assert cmp_info["n_stacked_k3_layers"] == 3.0
    assert cmp_info["receptive_field"] == 7.0
    assert cmp_info["large_kernel_weights"] == 7.0 * (32 ** 2)
    assert cmp_info["stacked_k3_weights"] == 9.0 * (32 ** 2)
    assert cmp_info["weight_ratio_stacked_over_large"] == pytest.approx(9.0 / 7.0)

    rf = compute_cumulative_receptive_field([(3, 1, 1), (3, 1, 1), (3, 1, 1)])
    assert rf == 7


def test_inception1d_forward_and_bottleneck_savings():
    model = Inception1DCNN(num_classes=5)
    x = torch.randn(4, 1, 5000)
    logits = model(x)
    assert logits.shape == (4, 5)
    logits.sum().backward()
    assert model.count_parameters() > 0

    # Matches Week 13 bottleneck principle: 1x1 reduction sharply cuts weights & MACs
    stats = compare_bottleneck_ops(
        in_channels=192, seq_len=1000, bottleneck_channels=16, out_channels=32, kernel_size=5
    )
    assert stats["weights_with_bottleneck"] < stats["weights_without_bottleneck"]
    assert stats["reduction_percent"] > 80.0


def test_imbalance_losses_and_focal_loss():
    train_labels = np.array([0] * 50 + [1] * 20 + [2] * 5)
    weights = compute_class_weights(train_labels, num_classes=3, mode="inverse")
    assert weights.shape == (3,)
    # Rarest class must receive the largest weight
    assert weights[2] > weights[1] > weights[0]

    logits = torch.randn(8, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 0, 1, 0, 2, 1])

    for name in ("ce", "weighted_ce", "focal", "weighted_focal"):
        criterion = build_loss(name, train_labels=train_labels, num_classes=3, gamma=2.0)
        loss = criterion(logits, targets)
        assert torch.isfinite(loss)
        assert loss.item() >= 0.0

    # Focal loss with gamma=0 and no alpha equals standard CrossEntropyLoss
    ce = torch.nn.CrossEntropyLoss()
    fl0 = FocalLoss(alpha=None, gamma=0.0)
    assert torch.isclose(ce(logits, targets), fl0(logits, targets), atol=1e-5)


def test_patient_disjoint_splits_have_zero_leakage():
    data = generate_synthetic_ecg_dataset(n_cases=30, windows_per_case=4, seq_len=500, fs=100, seed=123)
    splits = data["splits"]
    case_ids = data["case_ids"]

    tr_c = set(case_ids[splits["train"]].tolist())
    va_c = set(case_ids[splits["val"]].tolist())
    te_c = set(case_ids[splits["test"]].tolist())

    assert len(tr_c) > 0 and len(va_c) > 0 and len(te_c) > 0
    assert tr_c.isdisjoint(va_c)
    assert tr_c.isdisjoint(te_c)
    assert va_c.isdisjoint(te_c)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(case_ids)


def test_dataset_normalization():
    signals = np.random.randn(6, 500).astype(np.float32) * 5.0 + 10.0
    labels = np.array([0, 1, 2, 0, 1, 2])
    cases = np.array([1, 1, 2, 2, 3, 3])
    ds = ECGWindowDataset(signals, labels, cases, normalize=True)
    x0, y0, cid0 = ds[0]
    assert x0.shape == (1, 500)
    assert abs(float(x0.mean())) < 1e-4
    assert abs(float(x0.std(unbiased=False)) - 1.0) < 1e-3
    assert int(y0) == 0 and cid0 == 1


def test_metrics_and_patient_bootstrap_ci(tmp_path):
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    y_prob = np.array(
        [
            [0.85, 0.10, 0.05],
            [0.80, 0.15, 0.05],
            [0.10, 0.80, 0.10],
            [0.20, 0.70, 0.10],
            [0.10, 0.20, 0.70],
            [0.45, 0.40, 0.15],  # misclassified
            [0.90, 0.05, 0.05],
            [0.10, 0.85, 0.05],
        ]
    )
    case_ids = np.array([10, 10, 20, 20, 30, 30, 40, 40])
    metrics = compute_classification_metrics(y_true, y_prob, class_names=["A", "B", "C"])
    assert 0.0 <= metrics["macro_f1"] <= 1.0
    assert 0.0 <= metrics["balanced_accuracy"] <= 1.0
    assert metrics["macro_pr_auc"] is not None

    ci = patient_bootstrap_ci(y_true, y_prob, case_ids, n_bootstrap=40, seed=7)
    assert ci["n_cases"] == 4
    assert ci["macro_f1"]["ci_low"] <= ci["macro_f1"]["mean"] <= ci["macro_f1"]["ci_high"]

    cm_path = save_confusion_matrix_plot(
        metrics["confusion_matrix_counts"],
        metrics["confusion_matrix_normalized"],
        metrics["class_names"],
        tmp_path / "cm.png",
    )
    assert cm_path.exists()


def test_ece_and_temperature_scaling(tmp_path):
    # Overconfident miscalibrated validation logits -> temperature scaling should raise T > 1 and reduce val NLL
    rng = np.random.default_rng(0)
    n = 200
    val_labels = rng.integers(0, 3, size=n)
    raw = rng.normal(0.0, 1.0, size=(n, 3))
    for i, lbl in enumerate(val_labels):
        raw[i, lbl] += 1.2
    overconfident_logits = raw * 4.0  # artificially overconfident

    probs_before = torch.softmax(torch.tensor(overconfident_logits, dtype=torch.float32), dim=1).numpy()
    ece_before = compute_ece(val_labels, probs_before, n_bins=10)

    scaler = TemperatureScaler()
    fit_info = scaler.fit(overconfident_logits, val_labels)
    assert fit_info["temperature"] > 1.0
    assert fit_info["val_nll_after"] <= fit_info["val_nll_before"] + 1e-6

    probs_after = scaler.predict_probs(overconfident_logits)
    ece_after = compute_ece(val_labels, probs_after, n_bins=10)
    assert ece_after["ece"] < ece_before["ece"]

    rel_path = save_reliability_diagram(
        ece_before=ece_before,
        ece_after=ece_after,
        temperature=fit_info["temperature"],
        output_path=tmp_path / "rel.png",
    )
    assert rel_path.exists()
