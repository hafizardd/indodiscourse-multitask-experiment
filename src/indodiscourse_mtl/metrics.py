"""Prediction tie-breaking and binary classification metrics (zero_division=0)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def predict_from_logits(logits: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert binary logits ``[N, 2]`` to FP32 softmax probabilities and class labels.

    Exact probability ties (``p_1 == p_0``) resolve deterministically to class ``0``.
    """
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected logits with shape (N, 2), got {arr.shape}")
    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    preds = (probs[:, 1] > probs[:, 0]).astype(np.int64)
    return probs.astype(np.float32), preds


def compute_binary_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, Any]:
    """Compute Chapter III binary metrics with ``zero_division=0``."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    prec, rec, f1, support = precision_recall_fscore_support(
        yt, yp, labels=[0, 1], average=None, zero_division=0
    )
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "macro_f1": float((f1[0] + f1[1]) / 2.0),
        "precision_macro": float((prec[0] + prec[1]) / 2.0),
        "recall_macro": float((rec[0] + rec[1]) / 2.0),
        "precision_0": float(prec[0]),
        "recall_0": float(rec[0]),
        "f1_0": float(f1[0]),
        "support_0": int(support[0]),
        "precision_1": float(prec[1]),
        "recall_1": float(rec[1]),
        "f1_1": float(f1[1]),
        "support_1": int(support[1]),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }
