"""Split, cyclic rotation, class weight, train order, and Table 4 checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.data import build_paired_sample, read_jsonl
from indodiscourse_mtl.splits import (
    assign_stratified_group_folds,
    build_rotation_table_and_class_weights,
    compute_binary_class_weights,
    generate_deterministic_train_orders,
    get_cyclic_rotation,
    train_order_key,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_SNAPSHOT = (
    REPO_ROOT
    / "data"
    / "raw"
    / "8af8c0f00b05633c05cc41fbd7650178ababc892_indotoxic2024_annotated_data_v2_final.jsonl"
)


def test_cyclic_rotation_matches_table5() -> None:
    expected = {
        1: (1, 2, [3, 4, 5]),
        2: (2, 3, [1, 4, 5]),
        3: (3, 4, [1, 2, 5]),
        4: (4, 5, [1, 2, 3]),
        5: (5, 1, [2, 3, 4]),
    }
    for k, (t_fold, v_fold, tr_folds) in expected.items():
        rot = get_cyclic_rotation(k, n_splits=5)
        assert rot["test_fold"] == t_fold
        assert rot["val_fold"] == v_fold
        assert rot["train_folds"] == tr_folds


def test_class_weight_formula() -> None:
    labels = np.array([0, 0, 0, 1], dtype=np.int64)
    w0, w1 = compute_binary_class_weights(labels)
    assert w0 == pytest.approx(4.0 / 6.0)
    assert w1 == pytest.approx(4.0 / 2.0)


def test_synthetic_splits_zero_leakage_and_deterministic_orders() -> None:
    rng = np.random.default_rng(7)
    rows = []
    for i in range(100):
        t = int(i % 4 >= 2)
        p = int(i % 2)
        rows.append(
            {
                "row_id": i,
                "text_id": f"t-{i}",
                "text": f"text {i // 2}",
                "toxicity_label": t,
                "polarized_label": p,
                "joint_label": t * 2 + p,
                "group_key": f"g_{i // 2}",
            }
        )
    df = (
        pd.DataFrame(rows)
        .sample(frac=1.0, random_state=int(rng.integers(0, 100)))
        .reset_index(drop=True)
    )
    folds_df, summary_df = assign_stratified_group_folds(
        df, n_splits=5, shuffle=True, random_state=42
    )
    assert summary_df["total_rows"].sum() == 100
    assert (folds_df.groupby("group_key")["fold"].nunique() == 1).all()

    rot_df, weights_dict = build_rotation_table_and_class_weights(folds_df, n_splits=5)
    assert len(rot_df) == 5
    for k in range(1, 6):
        assert (
            weights_dict[str(k)]["train_rows"]
            + weights_dict[str(k)]["val_rows"]
            + weights_dict[str(k)]["test_rows"]
            == 100
        )

    orders_a = generate_deterministic_train_orders(folds_df, seeds=(42, 43, 44), epochs=3)
    orders_b = generate_deterministic_train_orders(folds_df, seeds=(42, 43, 44), epochs=3)
    assert len(orders_a) == 45
    assert np.array_equal(orders_a[train_order_key(1, 42, 1)], orders_b[train_order_key(1, 42, 1)])
    assert not np.array_equal(
        orders_a[train_order_key(1, 42, 1)], orders_a[train_order_key(1, 43, 1)]
    )
    assert not np.array_equal(
        orders_a[train_order_key(1, 42, 1)], orders_a[train_order_key(1, 42, 2)]
    )


@pytest.mark.skipif(not RAW_SNAPSHOT.is_file(), reason="Local raw snapshot not present")
def test_real_snapshot_matches_chapter3_table4_exact_folds() -> None:
    cfg = load_config()
    rows = read_jsonl(RAW_SNAPSHOT)
    sample_df, _, _ = build_paired_sample(rows, cfg)
    folds_df, summary_df = assign_stratified_group_folds(
        sample_df, n_splits=5, shuffle=True, random_state=42
    )
    expected = {
        1: (4087, 519, 186, 179, 4971),
        2: (4087, 518, 187, 179, 4971),
        3: (4088, 518, 186, 179, 4971),
        4: (4087, 518, 187, 179, 4971),
        5: (4087, 518, 187, 179, 4971),
    }
    for row in summary_df.itertuples():
        got = (row.label_0_0, row.label_0_1, row.label_1_0, row.label_1_1, row.total_rows)
        assert got == expected[row.fold], f"Fold {row.fold} mismatch: {got} != {expected[row.fold]}"

    rot_df, _ = build_rotation_table_and_class_weights(folds_df, n_splits=5)
    assert (rot_df["train_rows"] == 14913).all()
    assert (rot_df["val_rows"] == 4971).all()
    assert (rot_df["test_rows"] == 4971).all()
