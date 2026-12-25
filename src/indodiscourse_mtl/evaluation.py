"""Lambda selection, paired cluster bootstrap (Alg. 2), confusion matrices, and error analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from indodiscourse_mtl.config import TASKS, ExperimentConfig, build_run_matrix
from indodiscourse_mtl.metrics import compute_binary_classification_metrics
from indodiscourse_mtl.plotting import CONDITION_COLORS, PALETTE, apply_plot_style
from indodiscourse_mtl.training import is_run_complete
from indodiscourse_mtl.utils import read_json

LAMBDA_CONDITION_MAP: dict[float, str] = {
    0.3: "mtl_lambda_03",
    0.5: "mtl_lambda_05",
    0.7: "mtl_lambda_07",
}
STL_CONDITION_MAP: dict[str, str] = {
    "toxicity": "stl_toxicity",
    "polarization": "stl_polarization",
}


def discover_and_verify_all_runs(
    run_search_dirs: list[str | Path],
    folds_df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, int], pd.DataFrame]]:
    """Locate, validate, and load all 75 completed non-smoke runs across fold output dirs."""
    expected_runs = build_run_matrix(cfg)
    expected_ids = {r.run_id for r in expected_runs}
    found_dirs: dict[str, Path] = {}

    for root_item in run_search_dirs:
        root = Path(root_item)
        if not root.exists():
            continue
        for manifest_path in sorted(root.rglob("run_manifest.json")):
            run_dir = manifest_path.parent
            if not is_run_complete(run_dir):
                continue
            manifest = read_json(manifest_path)
            if manifest.get("smoke_test", False):
                continue
            run_id = manifest["run_id"]
            if run_id in expected_ids and run_id not in found_dirs:
                found_dirs[run_id] = run_dir

    missing = sorted(expected_ids - set(found_dirs))
    if missing:
        raise RuntimeError(
            f"Incomplete run set: found {len(found_dirs)}/{len(expected_ids)}. "
            f"First missing: {missing[:10]}"
        )

    records: list[dict[str, Any]] = []
    oof_preds: dict[tuple[str, int, int], pd.DataFrame] = {}
    expected_row_ids = set(folds_df["row_id"].astype(int).tolist())

    for run in expected_runs:
        run_dir = found_dirs[run.run_id]
        manifest = read_json(run_dir / "run_manifest.json")
        oof_df = pd.read_parquet(run_dir / "oof_test_predictions.parquet")
        records.append({**manifest, "run_dir": str(run_dir)})
        oof_preds[(run.condition.name, run.fold, run.seed)] = oof_df

    # Verify full non-overlapping 24,855-row OOF coverage for every (condition, seed).
    for cond_name in cfg.training["conditions"]:
        for seed in cfg.training["seeds"]:
            seed_int = int(seed)
            parts = [
                oof_preds[(cond_name, k, seed_int)] for k in range(1, int(cfg.split["folds"]) + 1)
            ]
            concat = pd.concat(parts, ignore_index=True)
            if len(concat) != len(folds_df):
                raise ValueError(
                    f"OOF count mismatch for ({cond_name}, seed={seed_int}): "
                    f"{len(concat)} != {len(folds_df)}"
                )
            if set(concat["row_id"].astype(int).tolist()) != expected_row_ids:
                raise ValueError(f"OOF row_id coverage mismatch for ({cond_name}, seed={seed_int})")

    return records, oof_preds


def select_best_lambda_per_fold(
    run_records: list[dict[str, Any]],
    *,
    folds: tuple[int, ...] = (1, 2, 3, 4, 5),
    seeds: tuple[int, ...] = (42, 43, 44),
    tie_break: tuple[float, ...] = (0.5, 0.7, 0.3),
) -> tuple[pd.DataFrame, dict[int, float], pd.DataFrame]:
    """Select ``lambda*_k`` per fold using 3-seed mean validation macro-F1 (Eq. 11).

    Tie-breaking follows ``tie_break`` order (default ``0.5 -> 0.7 -> 0.3``).
    Test-set metrics are never accessed.
    """
    lookup = {(r["condition"], int(r["fold"]), int(r["seed"])): r for r in run_records}
    selection_rows = []
    breakdown_rows = []
    selected_map: dict[int, float] = {}

    for k in folds:
        candidates: list[tuple[float, int, float]] = []
        fold_means: dict[float, float] = {}
        for lam in sorted(LAMBDA_CONDITION_MAP):
            cond = LAMBDA_CONDITION_MAP[lam]
            tox_scores = []
            pol_scores = []
            avg_scores = []
            for s in seeds:
                rec = lookup[(cond, k, s)]
                t_val = float(rec["val_metrics"]["toxicity"]["macro_f1"])
                p_val = float(rec["val_metrics"]["polarization"]["macro_f1"])
                tox_scores.append(t_val)
                pol_scores.append(p_val)
                avg_scores.append(0.5 * (t_val + p_val))
            mean_avg = float(np.mean(avg_scores))
            fold_means[lam] = mean_avg
            priority = -tie_break.index(lam)  # higher is preferred on exact tie
            candidates.append((mean_avg, priority, lam))
            breakdown_rows.append(
                {
                    "fold": k,
                    "lambda_tox": lam,
                    "condition": cond,
                    "val_tox_macro_f1_mean": float(np.mean(tox_scores)),
                    "val_pol_macro_f1_mean": float(np.mean(pol_scores)),
                    "val_avg_macro_f1_mean": mean_avg,
                }
            )
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen_score, _, chosen_lam = candidates[0]
        selected_map[k] = float(chosen_lam)
        selection_rows.append(
            {
                "fold": k,
                "val_avg_lambda_03": fold_means[0.3],
                "val_avg_lambda_05": fold_means[0.5],
                "val_avg_lambda_07": fold_means[0.7],
                "selected_lambda": float(chosen_lam),
                "selected_condition": LAMBDA_CONDITION_MAP[chosen_lam],
                "selected_val_avg_macro_f1": chosen_score,
            }
        )

    return pd.DataFrame(selection_rows), selected_map, pd.DataFrame(breakdown_rows)


def summarize_oof_metrics(
    run_records: list[dict[str, Any]],
    selected_lambda_map: dict[int, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize OOF metrics over 15 (fold, seed) pairs for all conditions and MTL(lambda*_k)."""
    per_run_rows = []
    for rec in run_records:
        k = int(rec["fold"])
        s = int(rec["seed"])
        cond = rec["condition"]
        for task in rec["tasks"]:
            tm = rec["test_metrics"][task]
            vm = rec["val_metrics"][task]
            per_run_rows.append(
                {
                    "condition": cond,
                    "fold": k,
                    "seed": s,
                    "task": task,
                    "val_macro_f1": float(vm["macro_f1"]),
                    "macro_f1": float(tm["macro_f1"]),
                    "precision_macro": float(tm["precision_macro"]),
                    "recall_macro": float(tm["recall_macro"]),
                    "precision_0": float(tm["precision_0"]),
                    "recall_0": float(tm["recall_0"]),
                    "f1_0": float(tm["f1_0"]),
                    "precision_1": float(tm["precision_1"]),
                    "recall_1": float(tm["recall_1"]),
                    "f1_1": float(tm["f1_1"]),
                }
            )
            if cond == LAMBDA_CONDITION_MAP.get(selected_lambda_map.get(k, -1.0)):
                per_run_rows.append(
                    {
                        "condition": "mtl_selected",
                        "fold": k,
                        "seed": s,
                        "task": task,
                        "val_macro_f1": float(vm["macro_f1"]),
                        "macro_f1": float(tm["macro_f1"]),
                        "precision_macro": float(tm["precision_macro"]),
                        "recall_macro": float(tm["recall_macro"]),
                        "precision_0": float(tm["precision_0"]),
                        "recall_0": float(tm["recall_0"]),
                        "f1_0": float(tm["f1_0"]),
                        "precision_1": float(tm["precision_1"]),
                        "recall_1": float(tm["recall_1"]),
                        "f1_1": float(tm["f1_1"]),
                    }
                )

    per_run_df = pd.DataFrame(per_run_rows)
    summary_rows = []
    for (cond, task), grp in per_run_df.groupby(["condition", "task"], sort=True):
        summary_rows.append(
            {
                "condition": cond,
                "task": task,
                "n_runs": int(len(grp)),
                "val_macro_f1_mean": float(grp["val_macro_f1"].mean()),
                "macro_f1_mean": float(grp["macro_f1"].mean()),
                "macro_f1_std_ddof1": float(grp["macro_f1"].std(ddof=1)),
                "macro_f1_std_ddof0": float(grp["macro_f1"].std(ddof=0)),
                "precision_macro_mean": float(grp["precision_macro"].mean()),
                "recall_macro_mean": float(grp["recall_macro"].mean()),
                "f1_0_mean": float(grp["f1_0"].mean()),
                "f1_1_mean": float(grp["f1_1"].mean()),
            }
        )
    summary_df = (
        pd.DataFrame(summary_rows).sort_values(["task", "condition"]).reset_index(drop=True)
    )
    return summary_df, per_run_df


def compute_paired_deltas(
    run_records: list[dict[str, Any]],
    selected_lambda_map: dict[int, float],
    *,
    folds: tuple[int, ...] = (1, 2, 3, 4, 5),
    seeds: tuple[int, ...] = (42, 43, 44),
) -> pd.DataFrame:
    """Compute Chapter III Eq. (12) paired ``MTL(lambda*_k) - STL(t)`` macro-F1 deltas."""
    lookup = {(r["condition"], int(r["fold"]), int(r["seed"])): r for r in run_records}
    rows = []
    for task in TASKS:
        stl_cond = STL_CONDITION_MAP[task]
        for k in folds:
            mtl_cond = LAMBDA_CONDITION_MAP[selected_lambda_map[k]]
            for s in seeds:
                mtl_f1 = float(lookup[(mtl_cond, k, s)]["test_metrics"][task]["macro_f1"])
                stl_f1 = float(lookup[(stl_cond, k, s)]["test_metrics"][task]["macro_f1"])
                rows.append(
                    {
                        "task": task,
                        "fold": k,
                        "seed": s,
                        "selected_lambda": selected_lambda_map[k],
                        "mtl_macro_f1": mtl_f1,
                        "stl_macro_f1": stl_f1,
                        "delta": mtl_f1 - stl_f1,
                    }
                )
    return pd.DataFrame(rows)


def _macro_f1_from_cm_counts(counts: np.ndarray) -> np.ndarray:
    """Exact macro-F1 (zero_division=0) from ``[..., 4]`` array of ``[TP, FP, FN, TN]``."""
    tp = counts[..., 0].astype(np.float64)
    fp = counts[..., 1].astype(np.float64)
    fn = counts[..., 2].astype(np.float64)
    tn = counts[..., 3].astype(np.float64)
    denom_1 = 2.0 * tp + fp + fn
    denom_0 = 2.0 * tn + fn + fp
    f1_1 = np.divide(2.0 * tp, denom_1, out=np.zeros_like(tp), where=denom_1 > 0.0)
    f1_0 = np.divide(2.0 * tn, denom_0, out=np.zeros_like(tn), where=denom_0 > 0.0)
    return 0.5 * (f1_0 + f1_1)


def _build_cluster_cm_matrix(
    df: pd.DataFrame,
    clusters_sorted: list[str],
    y_true_col: str,
    y_pred_col: str,
) -> np.ndarray:
    """Aggregate exact ``[TP, FP, FN, TN]`` counts per ``group_key`` cluster."""
    cluster_to_idx = {g: i for i, g in enumerate(clusters_sorted)}
    g_idx = df["group_key"].map(cluster_to_idx).to_numpy(dtype=np.int64)
    yt = df[y_true_col].to_numpy(dtype=np.int64)
    yp = df[y_pred_col].to_numpy(dtype=np.int64)

    mat = np.zeros((len(clusters_sorted), 4), dtype=np.int64)
    np.add.at(mat[:, 0], g_idx, ((yt == 1) & (yp == 1)).astype(np.int64))  # TP
    np.add.at(mat[:, 1], g_idx, ((yt == 0) & (yp == 1)).astype(np.int64))  # FP
    np.add.at(mat[:, 2], g_idx, ((yt == 1) & (yp == 0)).astype(np.int64))  # FN
    np.add.at(mat[:, 3], g_idx, ((yt == 0) & (yp == 0)).astype(np.int64))  # TN
    return mat


def run_paired_cluster_bootstrap(
    oof_preds: dict[tuple[str, int, int], pd.DataFrame],
    selected_lambda_map: dict[int, float],
    *,
    folds: tuple[int, ...] = (1, 2, 3, 4, 5),
    seeds: tuple[int, ...] = (42, 43, 44),
    resamples: int = 10000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run exact paired cluster bootstrap matching Chapter III Eq. (13)–(14) & Algorithm 2."""
    n_pairs = len(folds) * len(seeds)
    # Precompute cluster confusion counts per (task, fold, seed).
    clusters_by_fold: dict[int, list[str]] = {}
    mtl_cm: dict[tuple[str, int, int], np.ndarray] = {}
    stl_cm: dict[tuple[str, int, int], np.ndarray] = {}
    point_deltas: dict[str, list[float]] = {t: [] for t in TASKS}

    for k in folds:
        mtl_cond = LAMBDA_CONDITION_MAP[selected_lambda_map[k]]
        ref_df = oof_preds[(mtl_cond, k, seeds[0])]
        clusters_sorted = sorted(ref_df["group_key"].unique().tolist())
        clusters_by_fold[k] = clusters_sorted

        for task in TASKS:
            stl_cond = STL_CONDITION_MAP[task]
            yt_col = f"y_true_{task}"
            yp_col = f"y_pred_{task}"
            for s in seeds:
                df_mtl = oof_preds[(mtl_cond, k, s)].sort_values("row_id").reset_index(drop=True)
                df_stl = oof_preds[(stl_cond, k, s)].sort_values("row_id").reset_index(drop=True)
                if not np.array_equal(df_mtl["row_id"].to_numpy(), df_stl["row_id"].to_numpy()):
                    raise ValueError(
                        f"row_id mismatch in bootstrap for fold={k}, seed={s}, task={task}"
                    )
                m_mat = _build_cluster_cm_matrix(df_mtl, clusters_sorted, yt_col, yp_col)
                s_mat = _build_cluster_cm_matrix(df_stl, clusters_sorted, yt_col, yp_col)
                mtl_cm[(task, k, s)] = m_mat
                stl_cm[(task, k, s)] = s_mat
                point_deltas[task].append(
                    float(
                        _macro_f1_from_cm_counts(m_mat.sum(axis=0))
                        - _macro_f1_from_cm_counts(s_mat.sum(axis=0))
                    )
                )

    rng = np.random.default_rng(seed)
    boot_dists = {t: np.zeros(resamples, dtype=np.float64) for t in TASKS}

    # Preserve Algorithm 2 draw order: outer loop b, inner loop k.
    for b in range(resamples):
        fold_weights: dict[int, np.ndarray] = {}
        for k in folds:
            m_k = len(clusters_by_fold[k])
            drawn = rng.integers(0, m_k, size=m_k)
            fold_weights[k] = np.bincount(drawn, minlength=m_k)

        for task in TASKS:
            delta_sum = 0.0
            for k in folds:
                w = fold_weights[k]
                for s in seeds:
                    m_tot = w @ mtl_cm[(task, k, s)]
                    s_tot = w @ stl_cm[(task, k, s)]
                    delta_sum += float(
                        _macro_f1_from_cm_counts(m_tot) - _macro_f1_from_cm_counts(s_tot)
                    )
            boot_dists[task][b] = delta_sum / float(n_pairs)

    alpha = 1.0 - confidence_level
    lower_q = 100.0 * (alpha / 2.0)
    upper_q = 100.0 * (1.0 - alpha / 2.0)

    summary_rows = []
    for task in TASKS:
        dist = boot_dists[task]
        ci_low = float(np.percentile(dist, lower_q))
        ci_high = float(np.percentile(dist, upper_q))
        point_mean = float(np.mean(point_deltas[task]))
        if ci_low > 0.0:
            decision = "positive_transfer"
        elif ci_high < 0.0:
            decision = "negative_transfer"
        else:
            decision = "inconclusive"
        summary_rows.append(
            {
                "task": task,
                "n_fold_seed_pairs": n_pairs,
                "resamples": resamples,
                "bootstrap_seed": seed,
                "mean_delta": point_mean,
                "bootstrap_mean_delta": float(dist.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "decision": decision,
            }
        )
    return pd.DataFrame(summary_rows), boot_dists


def build_selected_oof_dataframe(
    oof_preds: dict[tuple[str, int, int], pd.DataFrame],
    selected_lambda_map: dict[int, float],
    *,
    folds: tuple[int, ...] = (1, 2, 3, 4, 5),
    seeds: tuple[int, ...] = (42, 43, 44),
) -> pd.DataFrame:
    """Assemble aligned 24,855-row OOF predictions per seed for STL and MTL(lambda*_k)."""
    seed_frames = []
    for s in seeds:
        tox_stl = (
            pd.concat(
                [oof_preds[(STL_CONDITION_MAP["toxicity"], k, s)] for k in folds], ignore_index=True
            )
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        pol_stl = (
            pd.concat(
                [oof_preds[(STL_CONDITION_MAP["polarization"], k, s)] for k in folds],
                ignore_index=True,
            )
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        mtl_sel = (
            pd.concat(
                [oof_preds[(LAMBDA_CONDITION_MAP[selected_lambda_map[k]], k, s)] for k in folds],
                ignore_index=True,
            )
            .sort_values("row_id")
            .reset_index(drop=True)
        )

        if not (
            np.array_equal(tox_stl["row_id"].to_numpy(), pol_stl["row_id"].to_numpy())
            and np.array_equal(tox_stl["row_id"].to_numpy(), mtl_sel["row_id"].to_numpy())
        ):
            raise ValueError(f"Aligned OOF row_id mismatch for seed {s}")

        seed_frames.append(
            pd.DataFrame(
                {
                    "row_id": tox_stl["row_id"].to_numpy(dtype=np.int64),
                    "fold": tox_stl["fold"].to_numpy(dtype=np.int64),
                    "seed": np.full(len(tox_stl), s, dtype=np.int64),
                    "y_true_toxicity": tox_stl["y_true_toxicity"].to_numpy(dtype=np.int64),
                    "y_true_polarization": pol_stl["y_true_polarization"].to_numpy(dtype=np.int64),
                    "stl_pred_toxicity": tox_stl["y_pred_toxicity"].to_numpy(dtype=np.int64),
                    "stl_pred_polarization": pol_stl["y_pred_polarization"].to_numpy(
                        dtype=np.int64
                    ),
                    "mtl_pred_toxicity": mtl_sel["y_pred_toxicity"].to_numpy(dtype=np.int64),
                    "mtl_pred_polarization": mtl_sel["y_pred_polarization"].to_numpy(
                        dtype=np.int64
                    ),
                }
            )
        )
    return pd.concat(seed_frames, ignore_index=True)


def compute_oof_confusion_matrices(
    aligned_oof_df: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> dict[str, Any]:
    """Compute per-seed 24,855-row OOF confusion matrices and 3-seed means."""
    result: dict[str, Any] = {}
    for task in TASKS:
        for model_key in ("stl", "mtl_selected"):
            pred_col = f"{'stl' if model_key == 'stl' else 'mtl'}_pred_{task}"
            true_col = f"y_true_{task}"
            per_seed: dict[str, list[list[int]]] = {}
            mats = []
            for s in seeds:
                sub = aligned_oof_df[aligned_oof_df["seed"] == s]
                m = compute_binary_classification_metrics(sub[true_col], sub[pred_col])[
                    "confusion_matrix"
                ]
                per_seed[str(s)] = m
                mats.append(np.asarray(m, dtype=np.float64))
            result[f"{task}_{model_key}"] = {
                "per_seed": per_seed,
                "mean": np.mean(mats, axis=0).tolist(),
            }
    return result


def compute_quadrant_error_analysis(
    aligned_oof_df: pd.DataFrame,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute 4-quadrant error counts and rates per seed first, then average over 3 seeds."""
    per_seed_rows = []
    quadrants = ((0, 0), (0, 1), (1, 0), (1, 1))
    for s in seeds:
        sub = aligned_oof_df[aligned_oof_df["seed"] == s]
        for qt, qp in quadrants:
            q_df = sub[(sub["y_true_toxicity"] == qt) & (sub["y_true_polarization"] == qp)]
            n_q = int(len(q_df))
            for task in TASKS:
                yt = q_df[f"y_true_{task}"].to_numpy()
                stl_err = int((q_df[f"stl_pred_{task}"].to_numpy() != yt).sum())
                mtl_err = int((q_df[f"mtl_pred_{task}"].to_numpy() != yt).sum())
                stl_rate = float(stl_err / n_q) if n_q > 0 else 0.0
                mtl_rate = float(mtl_err / n_q) if n_q > 0 else 0.0
                per_seed_rows.append(
                    {
                        "seed": s,
                        "quadrant": f"({qt},{qp})",
                        "task": task,
                        "quadrant_rows": n_q,
                        "stl_error_count": stl_err,
                        "stl_error_rate": stl_rate,
                        "mtl_error_count": mtl_err,
                        "mtl_error_rate": mtl_rate,
                        "delta_error_rate_mtl_minus_stl": mtl_rate - stl_rate,
                    }
                )
    per_seed_df = pd.DataFrame(per_seed_rows)
    mean_df = (
        per_seed_df.groupby(["quadrant", "task"], as_index=False)
        .agg(
            quadrant_rows=("quadrant_rows", "first"),
            stl_error_count_mean=("stl_error_count", "mean"),
            stl_error_rate_mean=("stl_error_rate", "mean"),
            mtl_error_count_mean=("mtl_error_count", "mean"),
            mtl_error_rate_mean=("mtl_error_rate", "mean"),
            delta_error_rate_mean=("delta_error_rate_mtl_minus_stl", "mean"),
        )
        .sort_values(["task", "quadrant"])
        .reset_index(drop=True)
    )
    return mean_df, per_seed_df


def plot_lambda_validation_tradeoff(val_breakdown_df: pd.DataFrame) -> Figure:
    """Plot validation macro-F1 across lambda values per fold and 5-fold mean."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    lambdas = sorted(val_breakdown_df["lambda_tox"].unique())
    mean_df = (
        val_breakdown_df.groupby("lambda_tox", as_index=False)[
            ["val_tox_macro_f1_mean", "val_pol_macro_f1_mean", "val_avg_macro_f1_mean"]
        ]
        .mean()
        .sort_values("lambda_tox")
    )

    axes[0].plot(
        mean_df["lambda_tox"],
        mean_df["val_tox_macro_f1_mean"],
        marker="o",
        color=PALETTE["blue"],
        linewidth=2,
        label="Toksisitas",
    )
    axes[0].plot(
        mean_df["lambda_tox"],
        mean_df["val_pol_macro_f1_mean"],
        marker="s",
        color=PALETTE["vermilion"],
        linewidth=2,
        label="Polarisasi",
    )
    axes[0].plot(
        mean_df["lambda_tox"],
        mean_df["val_avg_macro_f1_mean"],
        marker="^",
        color=PALETTE["teal"],
        linestyle="--",
        linewidth=2,
        label="Rata-rata 2 tugas",
    )
    axes[0].set_xticks(lambdas, [f"{v:.1f}" for v in lambdas])
    axes[0].set_xlabel("Bobot loss toksisitas (λ)")
    axes[0].set_ylabel("Validation macro-F1 (rata-rata 5 fold × 3 seed)")
    axes[0].set_title("Pertukaran Kinerja Validasi terhadap λ")
    axes[0].legend()

    for k, grp in val_breakdown_df.groupby("fold"):
        g = grp.sort_values("lambda_tox")
        axes[1].plot(
            g["lambda_tox"],
            g["val_avg_macro_f1_mean"],
            marker="o",
            alpha=0.85,
            label=f"Fold {k}",
        )
    axes[1].set_xticks(lambdas, [f"{v:.1f}" for v in lambdas])
    axes[1].set_xlabel("Bobot loss toksisitas (λ)")
    axes[1].set_ylabel("Rata-rata 2 tugas validation macro-F1 (3 seed)")
    axes[1].set_title("Pemilihan λ*_k per Fold (Data Validasi Saja)")
    axes[1].legend(ncol=2)
    fig.tight_layout()
    return fig


def plot_condition_macro_f1_comparison(summary_df: pd.DataFrame) -> Figure:
    """Plot mean ± SD OOF macro-F1 across all conditions and MTL(lambda*_k) per task."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    order_base = ["mtl_lambda_03", "mtl_lambda_05", "mtl_lambda_07", "mtl_selected"]

    for ax, task, title in zip(axes, TASKS, ("Toksisitas", "Polarisasi")):
        stl_name = STL_CONDITION_MAP[task]
        cond_order = [stl_name] + order_base
        sub = summary_df[summary_df["task"] == task].set_index("condition").reindex(cond_order)
        labels = ["STL", "MTL\nλ=0.3", "MTL\nλ=0.5", "MTL\nλ=0.7", "MTL\nλ*_k"]
        colors = [CONDITION_COLORS[c] for c in cond_order]
        bars = ax.bar(
            labels,
            sub["macro_f1_mean"],
            yerr=sub["macro_f1_std_ddof1"],
            capsize=4,
            color=colors,
            edgecolor="#343A40",
            lw=0.6,
        )
        for bar, val in zip(bars, sub["macro_f1_mean"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.004,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylabel("OOF macro-F1 (rata-rata ± SD, 15 pasangan)")
        ax.set_title(f"Kinerja OOF — {title}")
        y_min = max(0.0, float((sub["macro_f1_mean"] - sub["macro_f1_std_ddof1"]).min()) - 0.05)
        y_max = min(1.0, float((sub["macro_f1_mean"] + sub["macro_f1_std_ddof1"]).max()) + 0.06)
        ax.set_ylim(y_min, y_max)
    fig.tight_layout()
    return fig


def plot_bootstrap_ci_distributions(
    boot_summary_df: pd.DataFrame,
    boot_dists: dict[str, np.ndarray],
) -> Figure:
    """Plot paired cluster bootstrap distributions and 95% confidence intervals."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    for ax, task, title in zip(axes, TASKS, ("Toksisitas", "Polarisasi")):
        dist = boot_dists[task]
        row = boot_summary_df[boot_summary_df["task"] == task].iloc[0]
        ax.hist(dist, bins=50, color=PALETTE["sky"], edgecolor="white", linewidth=0.35, alpha=0.9)
        ax.axvline(0.0, color="#212529", linestyle="-", linewidth=1.4, label="Nol (tidak berbeda)")
        ax.axvline(
            row["mean_delta"],
            color=PALETTE["navy"],
            linestyle="--",
            linewidth=1.6,
            label=f"Mean Δ = {row['mean_delta']:+.4f}",
        )
        ax.axvline(
            row["ci_low"],
            color=PALETTE["vermilion"],
            linestyle=":",
            linewidth=1.6,
            label=f"95% CI [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]",
        )
        ax.axvline(row["ci_high"], color=PALETTE["vermilion"], linestyle=":", linewidth=1.6)
        ax.set_xlabel("Δ macro-F1 = MTL(λ*_k) − STL")
        ax.set_ylabel("Frekuensi bootstrap (B = 10.000)")
        ax.set_title(f"{title} — {row['decision']}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_oof_confusion_matrices(cm_dict: dict[str, Any]) -> Figure:
    """Plot 3-seed mean 24,855-row OOF confusion matrices for STL and MTL(lambda*_k)."""
    apply_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.6))
    panels = [
        (0, 0, "toxicity_stl", "Toksisitas — STL"),
        (0, 1, "toxicity_mtl_selected", "Toksisitas — MTL(λ*_k)"),
        (1, 0, "polarization_stl", "Polarisasi — STL"),
        (1, 1, "polarization_mtl_selected", "Polarisasi — MTL(λ*_k)"),
    ]
    for r, c, key, title in panels:
        ax = axes[r, c]
        mat = np.asarray(cm_dict[key]["mean"], dtype=np.float64)
        ax.imshow(mat, cmap="Blues")
        ax.grid(False)
        for rr in range(2):
            for cc in range(2):
                val = mat[rr, cc]
                txt_color = "white" if val > mat.max() * 0.5 else "#212529"
                ax.text(
                    cc, rr, f"{val:,.1f}", ha="center", va="center", color=txt_color, fontsize=10
                )
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(f"{title}\n(rata-rata 3 seed, N = 24.855)")
    fig.tight_layout()
    return fig


def plot_quadrant_error_rates(quad_mean_df: pd.DataFrame) -> Figure:
    """Plot mean error rates across the four ground-truth label quadrants."""
    apply_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    for ax, task, title in zip(axes, TASKS, ("Toksisitas", "Polarisasi")):
        sub = quad_mean_df[quad_mean_df["task"] == task].sort_values("quadrant")
        x = np.arange(len(sub))
        w = 0.35
        b1 = ax.bar(
            x - w / 2,
            100.0 * sub["stl_error_rate_mean"],
            w,
            color=PALETTE["gray"],
            label="STL",
        )
        b2 = ax.bar(
            x + w / 2,
            100.0 * sub["mtl_error_rate_mean"],
            w,
            color=PALETTE["vermilion"],
            label="MTL(λ*_k)",
        )
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 1.0,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )
        ax.set_xticks(
            x,
            [f"{q}\n(n={int(n):,})" for q, n in zip(sub["quadrant"], sub["quadrant_rows"])],
        )
        ax.set_xlabel("Kuadran label sebenarnya (Toksisitas, Polarisasi)")
        ax.set_ylabel("Tingkat kesalahan rata-rata 3 seed (%)")
        ax.set_title(f"Error Analysis Kuadran — {title}")
        ax.set_ylim(
            0,
            min(
                115.0,
                max(
                    100.0 * sub[["stl_error_rate_mean", "mtl_error_rate_mean"]].max().max() + 14.0,
                    20.0,
                ),
            ),
        )
        ax.legend()
    fig.tight_layout()
    return fig
