"""Five-fold StratifiedGroupKFold, cyclic 3/1/1 rotation, class weights, and train orders."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.model_selection import StratifiedGroupKFold

from indodiscourse_mtl.config import TASKS
from indodiscourse_mtl.plotting import PALETTE, apply_plot_style


def assign_stratified_group_folds(
    sample_df: pd.DataFrame,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign 1-indexed ``fold`` labels matching Chapter III Table 4."""
    required = {"row_id", "toxicity_label", "polarized_label", "joint_label", "group_key"}
    missing = required - set(sample_df.columns)
    if missing:
        raise ValueError(f"sample_df missing columns: {sorted(missing)}")

    df = sample_df.sort_values("row_id").reset_index(drop=True).copy()
    x_dummy = np.arange(len(df))
    y_strat = df["joint_label"].to_numpy(dtype=np.int64)
    groups = df["group_key"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)
    fold_ids = np.zeros(len(df), dtype=np.int64)
    for k, (_, test_idx) in enumerate(sgkf.split(x_dummy, y_strat, groups), start=1):
        fold_ids[test_idx] = k

    if (fold_ids == 0).any():
        raise RuntimeError("Some rows were not assigned to a fold")
    df["fold"] = fold_ids

    # Assert zero group_key overlap across folds.
    group_to_nfolds = df.groupby("group_key")["fold"].nunique()
    leaked = int((group_to_nfolds > 1).sum())
    if leaked > 0:
        raise AssertionError(f"Group leakage detected: {leaked} group_key values span >1 fold")

    summary_rows = []
    for k in range(1, n_splits + 1):
        sub = df[df["fold"] == k]
        summary_rows.append(
            {
                "fold": k,
                "label_0_0": int(
                    ((sub["toxicity_label"] == 0) & (sub["polarized_label"] == 0)).sum()
                ),
                "label_0_1": int(
                    ((sub["toxicity_label"] == 0) & (sub["polarized_label"] == 1)).sum()
                ),
                "label_1_0": int(
                    ((sub["toxicity_label"] == 1) & (sub["polarized_label"] == 0)).sum()
                ),
                "label_1_1": int(
                    ((sub["toxicity_label"] == 1) & (sub["polarized_label"] == 1)).sum()
                ),
                "total_rows": int(len(sub)),
                "unique_clusters": int(sub["group_key"].nunique()),
            }
        )
    return df, pd.DataFrame(summary_rows)


def get_cyclic_rotation(fold_k: int, n_splits: int = 5) -> dict[str, Any]:
    """Return cyclic 3-train / 1-val / 1-test fold assignment (Chapter III Table 5)."""
    if not (1 <= fold_k <= n_splits):
        raise ValueError(f"fold_k must be in 1..{n_splits}, got {fold_k}")
    test_fold = int(fold_k)
    val_fold = (test_fold % n_splits) + 1
    train_folds = sorted(f for f in range(1, n_splits + 1) if f not in {test_fold, val_fold})
    return {
        "fold": test_fold,
        "test_fold": test_fold,
        "val_fold": val_fold,
        "train_folds": train_folds,
    }


def compute_binary_class_weights(labels: np.ndarray) -> list[float]:
    """Compute Chapter III Eq. (4) inverse-frequency class weights ``N / (2 * N_c)``."""
    arr = np.asarray(labels, dtype=np.int64)
    total = len(arr)
    n0 = int((arr == 0).sum())
    n1 = int((arr == 1).sum())
    if n0 == 0 or n1 == 0:
        raise ValueError(f"Cannot compute binary class weights with counts n0={n0}, n1={n1}")
    return [float(total / (2.0 * n0)), float(total / (2.0 * n1))]


def build_rotation_table_and_class_weights(
    folds_df: pd.DataFrame,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Compute rotation counts, verify zero group leakage, and compute train-only weights."""
    rotation_rows = []
    weights_by_fold: dict[str, dict[str, Any]] = {}

    for k in range(1, n_splits + 1):
        rot = get_cyclic_rotation(k, n_splits=n_splits)
        train_df = folds_df[folds_df["fold"].isin(rot["train_folds"])]
        val_df = folds_df[folds_df["fold"] == rot["val_fold"]]
        test_df = folds_df[folds_df["fold"] == rot["test_fold"]]

        g_train = set(train_df["group_key"].unique())
        g_val = set(val_df["group_key"].unique())
        g_test = set(test_df["group_key"].unique())
        if (g_train & g_val) or (g_train & g_test) or (g_val & g_test):
            raise AssertionError(f"Group leakage detected inside rotation fold {k}")

        class_weights = {
            "toxicity": compute_binary_class_weights(train_df["toxicity_label"].to_numpy()),
            "polarization": compute_binary_class_weights(train_df["polarized_label"].to_numpy()),
        }
        rotation_rows.append(
            {
                "fold": k,
                "train_folds": str(rot["train_folds"]),
                "train_rows": int(len(train_df)),
                "val_fold": rot["val_fold"],
                "val_rows": int(len(val_df)),
                "test_fold": rot["test_fold"],
                "test_rows": int(len(test_df)),
                "tox_w0": class_weights["toxicity"][0],
                "tox_w1": class_weights["toxicity"][1],
                "pol_w0": class_weights["polarization"][0],
                "pol_w1": class_weights["polarization"][1],
            }
        )
        weights_by_fold[str(k)] = {
            **rot,
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "class_weights": class_weights,
        }

    return pd.DataFrame(rotation_rows), weights_by_fold


def train_order_key(fold: int, seed: int, epoch: int) -> str:
    """Canonical NPZ key for shared ``(fold, seed, epoch)`` training index order."""
    return f"fold{fold}_seed{seed}_epoch{epoch}"


def generate_deterministic_train_orders(
    folds_df: pd.DataFrame,
    seeds: tuple[int, ...] | list[int] = (42, 43, 44),
    epochs: int = 3,
    n_splits: int = 5,
) -> dict[str, np.ndarray]:
    """Pre-generate shared deterministic training-position permutations for all runs.

    Positions index directly into the row-id-sorted ``sample.parquet`` / ``tokenized_inputs``
    tables (``0..N-1``). Every condition on the same ``(fold, seed, epoch)`` reads the exact
    same sequence.
    """
    ordered_df = folds_df.sort_values("row_id").reset_index(drop=True)
    orders: dict[str, np.ndarray] = {}
    for k in range(1, n_splits + 1):
        rot = get_cyclic_rotation(k, n_splits=n_splits)
        train_positions = ordered_df.index[ordered_df["fold"].isin(rot["train_folds"])].to_numpy(
            dtype=np.int32
        )
        for seed in seeds:
            for epoch in range(1, epochs + 1):
                rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(k), int(epoch)]))
                perm = rng.permutation(train_positions).astype(np.int32)
                orders[train_order_key(k, int(seed), epoch)] = perm
    return orders


def plot_fold_label_balance(fold_summary_df: pd.DataFrame) -> Figure:
    """Plot stacked label-pair balance across the five StratifiedGroupKFold folds."""
    apply_plot_style()
    cols = ["label_0_0", "label_0_1", "label_1_0", "label_1_1"]
    names = ["(0,0)", "(0,1)", "(1,0)", "(1,1)"]
    colors = [PALETTE["navy"], PALETTE["sky"], PALETTE["orange"], PALETTE["vermilion"]]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    x = fold_summary_df["fold"].astype(str).tolist()
    bottom = np.zeros(len(fold_summary_df), dtype=np.float64)
    for col, name, color in zip(cols, names, colors):
        vals = fold_summary_df[col].to_numpy(dtype=np.float64)
        axes[0].bar(x, vals, bottom=bottom, label=name, color=color, width=0.58)
        bottom += vals
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Jumlah baris")
    axes[0].set_title("Komposisi Pasangan Label per Fold")
    axes[0].legend(title="(Tox, Pol)", loc="lower right", ncol=2)

    minor_cols = ["label_0_1", "label_1_0", "label_1_1"]
    minor_names = ["(0,1)", "(1,0)", "(1,1)"]
    minor_colors = [PALETTE["sky"], PALETTE["orange"], PALETTE["vermilion"]]
    pos = np.arange(len(fold_summary_df))
    w = 0.26
    for idx, (col, name, color) in enumerate(zip(minor_cols, minor_names, minor_colors)):
        axes[1].bar(pos + (idx - 1) * w, fold_summary_df[col], w, label=name, color=color)
    axes[1].set_xticks(pos, [f"Fold {k}" for k in fold_summary_df["fold"]])
    axes[1].set_ylabel("Jumlah baris")
    axes[1].set_title("Perbandingan Sel Minoritas Antar-Fold")
    axes[1].legend(title="(Tox, Pol)")
    fig.tight_layout()
    return fig


def plot_cyclic_rotation_matrix(n_splits: int = 5) -> Figure:
    """Visualize the 5-fold cyclic 3-train / 1-val / 1-test rotation matrix."""
    apply_plot_style()
    mat = np.zeros((n_splits, n_splits), dtype=int)
    role_text = {}
    for k in range(1, n_splits + 1):
        rot = get_cyclic_rotation(k, n_splits=n_splits)
        for f in rot["train_folds"]:
            mat[k - 1, f - 1] = 0
            role_text[(k - 1, f - 1)] = "TRAIN"
        mat[k - 1, rot["val_fold"] - 1] = 1
        role_text[(k - 1, rot["val_fold"] - 1)] = "VAL"
        mat[k - 1, rot["test_fold"] - 1] = 2
        role_text[(k - 1, rot["test_fold"] - 1)] = "TEST"

    from matplotlib.colors import ListedColormap

    cmap = ListedColormap([PALETTE["blue"], PALETTE["orange"], PALETTE["vermilion"]])
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=2)
    ax.grid(False)
    for r in range(n_splits):
        for c in range(n_splits):
            ax.text(
                c,
                r,
                role_text[(r, c)],
                ha="center",
                va="center",
                color="white",
                fontsize=9.5,
                fontweight="bold",
            )
    ax.set_xticks(range(n_splits), [f"Fold {f}" for f in range(1, n_splits + 1)])
    ax.set_yticks(range(n_splits), [f"Putaran {k}" for k in range(1, n_splits + 1)])
    ax.set_title("Skema Rotasi 5-Fold (3 Train = 14.913, 1 Val = 4.971, 1 Test = 4.971)")
    fig.tight_layout()
    return fig


def plot_class_weights_per_fold(weights_by_fold: dict[str, dict[str, Any]]) -> Figure:
    """Plot inverse-frequency class weights computed strictly on 3-fold train splits."""
    apply_plot_style()
    folds = sorted(int(k) for k in weights_by_fold)
    x = np.arange(len(folds))
    w = 0.2

    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    series = [
        (
            "Toksisitas w0",
            [weights_by_fold[str(k)]["class_weights"][TASKS[0]][0] for k in folds],
            PALETTE["sky"],
        ),
        (
            "Toksisitas w1",
            [weights_by_fold[str(k)]["class_weights"][TASKS[0]][1] for k in folds],
            PALETTE["blue"],
        ),
        (
            "Polarisasi w0",
            [weights_by_fold[str(k)]["class_weights"][TASKS[1]][0] for k in folds],
            PALETTE["orange"],
        ),
        (
            "Polarisasi w1",
            [weights_by_fold[str(k)]["class_weights"][TASKS[1]][1] for k in folds],
            PALETTE["vermilion"],
        ),
    ]
    for idx, (label, vals, color) in enumerate(series):
        bars = ax.bar(x + (idx - 1.5) * w, vals, w, label=label, color=color)
        for bar, val in zip(bars, vals):
            if idx in (1, 3):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.12,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    ax.set_xticks(x, [f"Putaran {k}" for k in folds])
    ax.set_ylabel("Class weight N / (2 · N_c)")
    ax.set_title("Class Weight dari Training Fold Saja (Mencegah Kebocoran Val/Test)")
    ax.set_ylim(0, max(max(s[1]) for s in series) * 1.18)
    ax.legend(ncol=2)
    fig.tight_layout()
    return fig
