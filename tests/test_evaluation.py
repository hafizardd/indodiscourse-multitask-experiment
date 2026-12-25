"""Evaluation, lambda selection, exact bootstrap equivalence, CM, and quadrant tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from indodiscourse_mtl.evaluation import (
    LAMBDA_CONDITION_MAP,
    STL_CONDITION_MAP,
    build_selected_oof_dataframe,
    compute_oof_confusion_matrices,
    compute_paired_deltas,
    compute_quadrant_error_analysis,
    run_paired_cluster_bootstrap,
    select_best_lambda_per_fold,
)


def _mock_run_records_for_lambda_selection() -> list[dict]:
    records = []
    # Fold 1: exact tie between 0.3, 0.5, 0.7 -> must pick 0.5
    # Fold 2: exact tie between 0.3 and 0.7 (higher than 0.5) -> must pick 0.7
    # Fold 3: 0.3 strictly highest -> must pick 0.3
    scores = {
        1: {0.3: (0.70, 0.70), 0.5: (0.70, 0.70), 0.7: (0.70, 0.70)},
        2: {0.3: (0.80, 0.70), 0.5: (0.60, 0.60), 0.7: (0.75, 0.75)},
        3: {0.3: (0.90, 0.80), 0.5: (0.70, 0.70), 0.7: (0.70, 0.70)},
    }
    for k in (1, 2, 3):
        for s in (42, 43, 44):
            for lam, (vt, vp) in scores[k].items():
                records.append(
                    {
                        "condition": LAMBDA_CONDITION_MAP[lam],
                        "fold": k,
                        "seed": s,
                        "val_metrics": {
                            "toxicity": {"macro_f1": vt},
                            "polarization": {"macro_f1": vp},
                        },
                        "test_metrics": {
                            "toxicity": {"macro_f1": vt - 0.05},
                            "polarization": {"macro_f1": vp - 0.05},
                        },
                    }
                )
            for task in ("toxicity", "polarization"):
                records.append(
                    {
                        "condition": STL_CONDITION_MAP[task],
                        "fold": k,
                        "seed": s,
                        "val_metrics": {task: {"macro_f1": 0.65}},
                        "test_metrics": {task: {"macro_f1": 0.60}},
                    }
                )
    return records


def test_lambda_selection_tie_break_and_paired_deltas() -> None:
    records = _mock_run_records_for_lambda_selection()
    sel_df, sel_map, _ = select_best_lambda_per_fold(
        records, folds=(1, 2, 3), seeds=(42, 43, 44), tie_break=(0.5, 0.7, 0.3)
    )
    assert sel_map == {1: 0.5, 2: 0.7, 3: 0.3}
    assert len(sel_df) == 3

    deltas = compute_paired_deltas(records, sel_map, folds=(1, 2, 3), seeds=(42, 43, 44))
    assert len(deltas) == 18  # 3 folds * 3 seeds * 2 tasks
    tox_f3 = deltas[(deltas["task"] == "toxicity") & (deltas["fold"] == 3)]["delta"].iloc[0]
    assert tox_f3 == pytest.approx(0.85 - 0.60)


def test_cluster_bootstrap_matches_bruteforce_sklearn_exactly() -> None:
    folds = (1, 2)
    seeds = (42, 43)
    selected_map = {1: 0.5, 2: 0.5}
    rng_data = np.random.default_rng(123)
    oof_preds: dict[tuple[str, int, int], pd.DataFrame] = {}

    row_cursor = 0
    for k in folds:
        # 5 clusters per fold with unequal cluster sizes (1..3 rows)
        gkeys, rids, yt_t, yt_p = [], [], [], []
        for g in range(5):
            for _ in range((g % 3) + 1):
                gkeys.append(f"f{k}_g{g}")
                rids.append(row_cursor)
                yt_t.append(int(rng_data.integers(0, 2)))
                yt_p.append(int(rng_data.integers(0, 2)))
                row_cursor += 1
        for s in seeds:
            m_pt = rng_data.integers(0, 2, size=len(rids))
            m_pp = rng_data.integers(0, 2, size=len(rids))
            s_pt = rng_data.integers(0, 2, size=len(rids))
            s_pp = rng_data.integers(0, 2, size=len(rids))
            oof_preds[("mtl_lambda_05", k, s)] = pd.DataFrame(
                {
                    "row_id": rids,
                    "fold": k,
                    "seed": s,
                    "group_key": gkeys,
                    "y_true_toxicity": yt_t,
                    "y_pred_toxicity": m_pt,
                    "y_true_polarization": yt_p,
                    "y_pred_polarization": m_pp,
                }
            )
            oof_preds[("stl_toxicity", k, s)] = pd.DataFrame(
                {
                    "row_id": rids,
                    "fold": k,
                    "seed": s,
                    "group_key": gkeys,
                    "y_true_toxicity": yt_t,
                    "y_pred_toxicity": s_pt,
                }
            )
            oof_preds[("stl_polarization", k, s)] = pd.DataFrame(
                {
                    "row_id": rids,
                    "fold": k,
                    "seed": s,
                    "group_key": gkeys,
                    "y_true_polarization": yt_p,
                    "y_pred_polarization": s_pp,
                }
            )

    fast_summary, fast_dists = run_paired_cluster_bootstrap(
        oof_preds, selected_map, folds=folds, seeds=seeds, resamples=40, seed=42
    )

    # Brute-force row-expanded sklearn verification using the exact same RNG sequence.
    rng = np.random.default_rng(42)
    brute = {"toxicity": np.zeros(40), "polarization": np.zeros(40)}
    for b in range(40):
        sampled_rows: dict[int, list[int]] = {}
        for k in folds:
            ref = oof_preds[("mtl_lambda_05", k, seeds[0])]
            clusters = sorted(ref["group_key"].unique().tolist())
            draws = rng.integers(0, len(clusters), size=len(clusters))
            idx_list = []
            for d in draws:
                g_name = clusters[int(d)]
                idx_list.extend(ref.index[ref["group_key"] == g_name].tolist())
            sampled_rows[k] = idx_list
        for task in ("toxicity", "polarization"):
            diffs = []
            for k in folds:
                idx = sampled_rows[k]
                for s in seeds:
                    df_m = (
                        oof_preds[("mtl_lambda_05", k, s)]
                        .sort_values("row_id")
                        .reset_index(drop=True)
                    )
                    df_s = (
                        oof_preds[(STL_CONDITION_MAP[task], k, s)]
                        .sort_values("row_id")
                        .reset_index(drop=True)
                    )
                    f_m = f1_score(
                        df_m[f"y_true_{task}"].iloc[idx],
                        df_m[f"y_pred_{task}"].iloc[idx],
                        labels=[0, 1],
                        average="macro",
                        zero_division=0,
                    )
                    f_s = f1_score(
                        df_s[f"y_true_{task}"].iloc[idx],
                        df_s[f"y_pred_{task}"].iloc[idx],
                        labels=[0, 1],
                        average="macro",
                        zero_division=0,
                    )
                    diffs.append(f_m - f_s)
            brute[task][b] = float(np.mean(diffs))

    assert np.allclose(fast_dists["toxicity"], brute["toxicity"], atol=1e-12, rtol=1e-12)
    assert np.allclose(fast_dists["polarization"], brute["polarization"], atol=1e-12, rtol=1e-12)
    assert set(fast_summary["decision"]).issubset(
        {"positive_transfer", "negative_transfer", "inconclusive"}
    )


def test_oof_cm_and_quadrant_error_analysis_no_triple_counting() -> None:
    folds = (1, 2)
    seeds = (42, 43, 44)
    selected_map = {1: 0.5, 2: 0.5}
    oof_preds = {}
    for k in folds:
        base_rids = [k * 10 + i for i in range(4)]
        yt_t = [0, 0, 1, 1]
        yt_p = [0, 1, 0, 1]
        for s in seeds:
            # Perfect MTL, 1 error on STL tox at quadrant (0,1)
            oof_preds[("mtl_lambda_05", k, s)] = pd.DataFrame(
                {
                    "row_id": base_rids,
                    "fold": k,
                    "seed": s,
                    "y_true_toxicity": yt_t,
                    "y_pred_toxicity": yt_t,
                    "y_true_polarization": yt_p,
                    "y_pred_polarization": yt_p,
                }
            )
            oof_preds[("stl_toxicity", k, s)] = pd.DataFrame(
                {
                    "row_id": base_rids,
                    "fold": k,
                    "seed": s,
                    "y_true_toxicity": yt_t,
                    "y_pred_toxicity": [0, 1, 1, 1],
                }
            )
            oof_preds[("stl_polarization", k, s)] = pd.DataFrame(
                {
                    "row_id": base_rids,
                    "fold": k,
                    "seed": s,
                    "y_true_polarization": yt_p,
                    "y_pred_polarization": yt_p,
                }
            )

    aligned = build_selected_oof_dataframe(oof_preds, selected_map, folds=folds, seeds=seeds)
    cms = compute_oof_confusion_matrices(aligned, seeds=seeds)
    assert cms["toxicity_mtl_selected"]["mean"] == [[4.0, 0.0], [0.0, 4.0]]
    assert cms["toxicity_stl"]["mean"] == [[2.0, 2.0], [0.0, 4.0]]

    q_mean, q_seed = compute_quadrant_error_analysis(aligned, seeds=seeds)
    assert len(q_seed) == 24  # 3 seeds * 4 quadrants * 2 tasks
    tox_mean = q_mean[q_mean["task"] == "toxicity"]
    assert int(tox_mean["quadrant_rows"].sum()) == 8  # Not triple-counted (24)!
    q01 = tox_mean[tox_mean["quadrant"] == "(0,1)"].iloc[0]
    assert q01["stl_error_rate_mean"] == pytest.approx(1.0)
    assert q01["mtl_error_rate_mean"] == pytest.approx(0.0)
