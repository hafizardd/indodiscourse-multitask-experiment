"""Training loop, dynamic padding, smoke test, and resumable fold runner (Algorithm 1)."""

from __future__ import annotations

import gc
import math
import shutil
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - fallback when tqdm is unavailable
    tqdm = None  # type: ignore[assignment]

from indodiscourse_mtl.config import ConditionSpec, ExperimentConfig, RunSpec, build_run_matrix
from indodiscourse_mtl.loss import compute_effective_batch_denominators, compute_microbatch_loss
from indodiscourse_mtl.metrics import compute_binary_classification_metrics, predict_from_logits
from indodiscourse_mtl.model import IndoBERTweetClassifier
from indodiscourse_mtl.splits import train_order_key
from indodiscourse_mtl.tokenization import verify_prepared_artifacts
from indodiscourse_mtl.utils import (
    collect_runtime_environment,
    read_json,
    seed_everything,
    sha256_file,
    write_json_atomic,
)


def format_duration(seconds: float) -> str:
    """Format seconds into a compact duration (e.g. ``45s``, ``12m 08s``, ``2h 14m``)."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _emit_line(message: str, *, use_tqdm: bool = False) -> None:
    if use_tqdm and tqdm is not None:
        tqdm.write(message)
    else:
        print(message)


def _collate_dynamic(
    input_ids_col: list[list[int]],
    masks_col: list[list[int]],
    indices: np.ndarray,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a microbatch or eval batch dynamically to its local maximum length."""
    batch_ids = [input_ids_col[int(i)] for i in indices]
    batch_masks = [masks_col[int(i)] for i in indices]
    max_len = max(len(seq) for seq in batch_ids)
    bsz = len(batch_ids)

    padded_ids = torch.full((bsz, max_len), fill_value=pad_token_id, dtype=torch.long)
    padded_masks = torch.zeros((bsz, max_len), dtype=torch.long)
    for row_pos, (ids, mask) in enumerate(zip(batch_ids, batch_masks)):
        length = len(ids)
        padded_ids[row_pos, :length] = torch.as_tensor(ids, dtype=torch.long)
        padded_masks[row_pos, :length] = torch.as_tensor(mask, dtype=torch.long)
    return padded_ids.to(device), padded_masks.to(device)


def partition_effective_batches(
    ordered_indices: np.ndarray,
    microbatch_size: int = 2,
    grad_accum_steps: int = 8,
) -> list[list[np.ndarray]]:
    """Partition an epoch order into effective-batch windows of microbatches."""
    arr = np.asarray(ordered_indices, dtype=np.int64)
    effective_size = microbatch_size * grad_accum_steps
    windows: list[list[np.ndarray]] = []
    for w_start in range(0, len(arr), effective_size):
        window_arr = arr[w_start : w_start + effective_size]
        microbatches = [
            window_arr[m_start : m_start + microbatch_size]
            for m_start in range(0, len(window_arr), microbatch_size)
        ]
        windows.append(microbatches)
    return windows


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    cfg: ExperimentConfig,
    total_steps: int,
) -> tuple[AdamW, LambdaLR]:
    """Build AdamW + linear decay to zero with zero warmup (Chapter III Eq. 7)."""
    opt_cfg = cfg.optimizer
    betas = (float(opt_cfg["betas"][0]), float(opt_cfg["betas"][1]))
    optimizer = AdamW(
        model.parameters(),
        lr=float(opt_cfg["lr"]),
        betas=betas,
        eps=float(opt_cfg["epsilon"]),
        weight_decay=float(opt_cfg["weight_decay"]),
    )

    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        return max(0.0, 1.0 - float(step) / float(total_steps))

    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
    return optimizer, scheduler


def _all_grads_finite(model: torch.nn.Module) -> bool:
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all().item():
            return False
    return True


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    *,
    input_ids_col: list[list[int]],
    masks_col: list[list[int]],
    labels_by_task: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    indices: np.ndarray,
    condition: ConditionSpec,
    fold: int,
    seed: int,
    pad_token_id: int,
    eval_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, dict[str, Any]], float, pd.DataFrame]:
    """Evaluate deterministically in FP32 and return metrics, selection score, and predictions."""
    model.eval()
    idx_arr = np.asarray(indices, dtype=np.int64)
    logits_store: dict[str, list[np.ndarray]] = {task: [] for task in condition.tasks}

    for start in range(0, len(idx_arr), eval_batch_size):
        batch_idx = idx_arr[start : start + eval_batch_size]
        input_ids, attention_mask = _collate_dynamic(
            input_ids_col, masks_col, batch_idx, pad_token_id, device
        )
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        for task in condition.tasks:
            logits_store[task].append(outputs[task].float().cpu().numpy())

    metrics_by_task: dict[str, dict[str, Any]] = {}
    pred_dict: dict[str, Any] = {
        "row_id": meta_df["row_id"].to_numpy(dtype=np.int64)[idx_arr],
        "text_id": meta_df["text_id"].to_numpy()[idx_arr],
        "group_key": meta_df["group_key"].to_numpy()[idx_arr],
        "fold": np.full(len(idx_arr), fold, dtype=np.int64),
        "seed": np.full(len(idx_arr), seed, dtype=np.int64),
        "condition": np.full(len(idx_arr), condition.name),
    }

    for task in condition.tasks:
        logits_arr = np.concatenate(logits_store[task], axis=0)
        probs_arr, preds_arr = predict_from_logits(logits_arr)
        y_true = labels_by_task[task][idx_arr]
        metrics_by_task[task] = compute_binary_classification_metrics(y_true, preds_arr)
        pred_dict[f"y_true_{task}"] = y_true.astype(np.int64)
        pred_dict[f"logit_{task}_0"] = logits_arr[:, 0].astype(np.float32)
        pred_dict[f"logit_{task}_1"] = logits_arr[:, 1].astype(np.float32)
        pred_dict[f"prob_{task}_0"] = probs_arr[:, 0].astype(np.float32)
        pred_dict[f"prob_{task}_1"] = probs_arr[:, 1].astype(np.float32)
        pred_dict[f"y_pred_{task}"] = preds_arr.astype(np.int64)

    if condition.kind == "stl":
        selection_score = float(metrics_by_task[condition.tasks[0]]["macro_f1"])
    else:
        selection_score = 0.5 * (
            float(metrics_by_task["toxicity"]["macro_f1"])
            + float(metrics_by_task["polarization"]["macro_f1"])
        )
    return metrics_by_task, selection_score, pd.DataFrame(pred_dict)


def is_run_complete(run_dir: str | Path) -> bool:
    """Verify completed run manifest and SHA-256 digests of both prediction parquets."""
    root = Path(run_dir)
    manifest_path = root / "run_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = read_json(manifest_path)
    except Exception:
        return False
    if manifest.get("status") != "completed":
        return False
    artifacts = manifest.get("artifacts", {})
    for name in ("val_predictions.parquet", "oof_test_predictions.parquet"):
        path = root / name
        if not path.is_file() or name not in artifacts:
            return False
        if sha256_file(path) != artifacts[name].get("sha256"):
            return False
    return True


def train_single_run(
    run: RunSpec,
    *,
    input_ids_col: list[list[int]],
    masks_col: list[list[int]],
    labels_by_task: dict[str, np.ndarray],
    meta_df: pd.DataFrame,
    epoch_train_orders: list[np.ndarray],
    val_indices: np.ndarray,
    test_indices: np.ndarray,
    class_weights_raw: dict[str, list[float]],
    pad_token_id: int,
    cfg: ExperimentConfig,
    output_dir: str | Path,
    device: torch.device | None = None,
    epochs: int | None = None,
    model_factory: Callable[[ConditionSpec], torch.nn.Module] | None = None,
    grad_hook_before_step: Callable[[torch.nn.Module, int], None] | None = None,
    is_smoke_test: bool = False,
    show_progress: bool = False,
    run_label: str | None = None,
) -> dict[str, Any]:
    """Execute one complete STL or MTL training run following Chapter III Algorithm 1."""
    start_time = time.perf_counter()
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (cfg.training["precision"] == "fp16") and (target_device.type == "cuda")
    amp_device = "cuda" if target_device.type == "cuda" else "cpu"

    n_epochs = int(epochs if epochs is not None else cfg.training["epochs"])
    microbatch_size = int(cfg.training["microbatch_size"])
    grad_accum_steps = int(cfg.training["gradient_accumulation_steps"])
    eval_batch_size = int(cfg.training["eval_batch_size"])
    max_grad_norm = float(cfg.training["max_grad_norm"])

    if len(epoch_train_orders) != n_epochs:
        raise ValueError(f"Expected {n_epochs} epoch orders, got {len(epoch_train_orders)}")

    seed_everything(run.seed)
    if model_factory is not None:
        model = model_factory(run.condition)
    else:
        model = IndoBERTweetClassifier.from_pretrained(
            repo_id=cfg.model["repo_id"],
            revision=cfg.model["revision"],
            tasks=run.condition.tasks,
            dropout=float(cfg.model["dropout"]),
            num_labels=int(cfg.model["num_labels"]),
        )
    model.to(target_device)

    effective_steps_per_epoch = math.ceil(
        len(epoch_train_orders[0]) / float(microbatch_size * grad_accum_steps)
    )
    total_steps = sum(
        math.ceil(len(order) / float(microbatch_size * grad_accum_steps))
        for order in epoch_train_orders
    )
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg, total_steps=total_steps)
    scaler = torch.amp.GradScaler(amp_device, enabled=use_fp16)

    cw_tensors = {
        task: torch.tensor(class_weights_raw[task], dtype=torch.float32, device=target_device)
        for task in run.condition.tasks
    }

    best_score = -float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, dict[str, Any]] | None = None
    best_val_preds: pd.DataFrame | None = None

    optimizer_steps = 0
    overflow_steps = 0
    epoch_history: list[dict[str, Any]] = []
    peak_vram_gb = 0.0

    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    global_window_idx = 0
    epoch_durations: list[float] = []
    use_bar = bool(show_progress and tqdm is not None)
    step_bar = (
        tqdm(
            total=total_steps,
            desc=run_label or run.run_id,
            unit="step",
            leave=False,
            dynamic_ncols=True,
            mininterval=1.0,
        )
        if use_bar
        else None
    )
    try:
        for epoch in range(1, n_epochs + 1):
            epoch_t0 = time.perf_counter()
            model.train()
            windows = partition_effective_batches(
                epoch_train_orders[epoch - 1],
                microbatch_size=microbatch_size,
                grad_accum_steps=grad_accum_steps,
            )
            loss_sums: dict[str, float] = {t: 0.0 for t in run.condition.tasks}
            total_loss_sum = 0.0

            for win_pos, window in enumerate(windows, start=1):
                optimizer.zero_grad(set_to_none=True)
                window_all = np.concatenate(window, axis=0)
                window_targets = {
                    t: torch.as_tensor(
                        labels_by_task[t][window_all], dtype=torch.long, device=target_device
                    )
                    for t in run.condition.tasks
                }
                denominators = compute_effective_batch_denominators(window_targets, cw_tensors)
                window_loss_val = 0.0

                for mb_idx in window:
                    input_ids, attention_mask = _collate_dynamic(
                        input_ids_col, masks_col, mb_idx, pad_token_id, target_device
                    )
                    mb_targets = {
                        t: torch.as_tensor(
                            labels_by_task[t][mb_idx], dtype=torch.long, device=target_device
                        )
                        for t in run.condition.tasks
                    }
                    with torch.amp.autocast(
                        device_type=amp_device, dtype=torch.float16, enabled=use_fp16
                    ):
                        logits_by_task = model(input_ids=input_ids, attention_mask=attention_mask)
                    mb_loss, mb_task_vals = compute_microbatch_loss(
                        logits_by_task=logits_by_task,
                        targets_by_task=mb_targets,
                        class_weights=cw_tensors,
                        denominators=denominators,
                        condition=run.condition,
                    )
                    scaler.scale(mb_loss).backward()
                    window_loss_val += float(mb_loss.detach().item())
                    for t, val in mb_task_vals.items():
                        loss_sums[t] += val

                total_loss_sum += window_loss_val

                if use_fp16:
                    scaler.unscale_(optimizer)
                if grad_hook_before_step is not None:
                    grad_hook_before_step(model, global_window_idx)

                all_finite = _all_grads_finite(model)
                if all_finite:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                    if use_fp16:
                        scale_before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        if scaler.get_scale() >= scale_before:
                            scheduler.step()
                            optimizer_steps += 1
                        else:
                            overflow_steps += 1
                    else:
                        optimizer.step()
                        scheduler.step()
                        optimizer_steps += 1
                else:
                    if use_fp16:
                        scaler.step(optimizer)
                        scaler.update()
                    overflow_steps += 1
                global_window_idx += 1

                if step_bar is not None:
                    step_bar.update(1)
                    step_bar.set_postfix(
                        ep=f"{epoch}/{n_epochs}",
                        loss=f"{(total_loss_sum / win_pos):.4f}",
                        lr=f"{scheduler.get_last_lr()[0]:.2e}",
                        ovf=overflow_steps,
                    )

            if step_bar is not None:
                step_bar.set_postfix(ep=f"{epoch}/{n_epochs}", phase="val", ovf=overflow_steps)

            val_metrics, val_score, val_preds = evaluate_model(
                model,
                input_ids_col=input_ids_col,
                masks_col=masks_col,
                labels_by_task=labels_by_task,
                meta_df=meta_df,
                indices=val_indices,
                condition=run.condition,
                fold=run.fold,
                seed=run.seed,
                pad_token_id=pad_token_id,
                eval_batch_size=eval_batch_size,
                device=target_device,
            )

            is_best = val_score > best_score
            if is_best:
                best_score = val_score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = val_metrics
                best_val_preds = val_preds

            epoch_elapsed = round(time.perf_counter() - epoch_t0, 2)
            epoch_durations.append(epoch_elapsed)
            epoch_record = {
                "epoch": epoch,
                "train_loss": round(total_loss_sum / max(len(windows), 1), 6),
                "task_train_loss": {
                    t: round(loss_sums[t] / max(len(windows), 1), 6) for t in run.condition.tasks
                },
                "val_selection_score": float(val_score),
                "val_macro_f1": {t: float(val_metrics[t]["macro_f1"]) for t in run.condition.tasks},
                "is_best_checkpoint": bool(is_best),
                "lr_after_epoch": float(scheduler.get_last_lr()[0]),
                "elapsed_sec": epoch_elapsed,
            }
            epoch_history.append(epoch_record)

            if show_progress:
                remaining_eps = n_epochs - epoch
                avg_ep = sum(epoch_durations) / len(epoch_durations)
                ep_eta = format_duration(avg_ep * remaining_eps) if remaining_eps > 0 else "0s"
                f1_parts = " ".join(
                    f"val_{t[:3]}={val_metrics[t]['macro_f1']:.4f}" for t in run.condition.tasks
                )
                best_mark = " ★ best" if is_best else ""
                _emit_line(
                    f"  ep {epoch}/{n_epochs} | loss={epoch_record['train_loss']:.4f} | "
                    f"{f1_parts}{best_mark} | {format_duration(epoch_elapsed)} | "
                    f"session_eta={ep_eta}",
                    use_tqdm=use_bar,
                )

        if best_state is None or best_val_metrics is None or best_val_preds is None:
            raise RuntimeError(f"No valid checkpoint saved for run {run.run_id}")

        if step_bar is not None:
            step_bar.set_postfix(ep=f"{n_epochs}/{n_epochs}", phase="test", ovf=overflow_steps)

        model.load_state_dict({k: v.to(target_device) for k, v in best_state.items()})
        test_metrics, test_score, test_preds = evaluate_model(
            model,
            input_ids_col=input_ids_col,
            masks_col=masks_col,
            labels_by_task=labels_by_task,
            meta_df=meta_df,
            indices=test_indices,
            condition=run.condition,
            fold=run.fold,
            seed=run.seed,
            pad_token_id=pad_token_id,
            eval_batch_size=eval_batch_size,
            device=target_device,
        )
    finally:
        if step_bar is not None:
            step_bar.close()

    if target_device.type == "cuda":
        peak_vram_gb = round(torch.cuda.max_memory_allocated(target_device) / (1024**3), 3)

    run_dir = Path(output_dir) / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    val_path = run_dir / "val_predictions.parquet"
    test_path = run_dir / "oof_test_predictions.parquet"
    best_val_preds.to_parquet(val_path, index=False)
    test_preds.to_parquet(test_path, index=False)

    elapsed_sec = round(time.perf_counter() - start_time, 2)
    manifest: dict[str, Any] = {
        "status": "completed",
        "smoke_test": bool(is_smoke_test),
        "run_id": run.run_id,
        "condition": run.condition.name,
        "kind": run.condition.kind,
        "tasks": list(run.condition.tasks),
        "lambda_tox": run.condition.lambda_tox,
        "lambda_pol": run.condition.lambda_pol,
        "fold": int(run.fold),
        "seed": int(run.seed),
        "epochs": int(n_epochs),
        "planned_steps_per_epoch": int(effective_steps_per_epoch),
        "planned_total_steps": int(total_steps),
        "optimizer_steps": int(optimizer_steps),
        "overflow_steps": int(overflow_steps),
        "best_epoch": int(best_epoch),
        "best_val_selection_score": float(best_score),
        "val_metrics": best_val_metrics,
        "test_selection_score": float(test_score),
        "test_metrics": test_metrics,
        "class_weights_used": class_weights_raw,
        "precision": "fp16" if use_fp16 else "fp32",
        "elapsed_sec": elapsed_sec,
        "peak_vram_gb": peak_vram_gb,
        "model_repo_id": cfg.model["repo_id"],
        "model_revision": cfg.model["revision"],
        "epoch_history": epoch_history,
        "artifacts": {
            "val_predictions.parquet": {
                "rows": int(len(best_val_preds)),
                "sha256": sha256_file(val_path),
            },
            "oof_test_predictions.parquet": {
                "rows": int(len(test_preds)),
                "sha256": sha256_file(test_path),
            },
        },
        "config": cfg.raw,
    }
    write_json_atomic(run_dir / "run_manifest.json", manifest)

    # Enforce checkpoint_retention = "delete_after_oof_saved"
    del best_state, model, optimizer, scheduler, scaler
    gc.collect()
    if target_device.type == "cuda":
        torch.cuda.empty_cache()

    return manifest


def _load_prepared_arrays(
    prep_dir: str | Path,
) -> tuple[
    pd.DataFrame,
    list[list[int]],
    list[list[int]],
    dict[str, np.ndarray],
    dict[str, Any],
    dict[str, np.ndarray],
    int,
]:
    root = Path(prep_dir)
    manifest = verify_prepared_artifacts(root)
    folds_df = (
        pd.read_parquet(root / "fold_assignments.parquet")
        .sort_values("row_id")
        .reset_index(drop=True)
    )
    tokens_df = (
        pd.read_parquet(root / "tokenized_inputs.parquet")
        .sort_values("row_id")
        .reset_index(drop=True)
    )
    rot_weights = read_json(root / "rotation_and_weights.json")
    with np.load(root / "train_orders.npz") as npz:
        orders = {k: npz[k].copy() for k in npz.files}

    input_ids_col = [list(x) for x in tokens_df["input_ids"].tolist()]
    masks_col = [list(x) for x in tokens_df["attention_mask"].tolist()]
    labels_by_task = {
        "toxicity": folds_df["toxicity_label"].to_numpy(dtype=np.int64),
        "polarization": folds_df["polarized_label"].to_numpy(dtype=np.int64),
    }
    pad_token_id = int(manifest.get("tokenization", {}).get("pad_token_id", 0))
    return folds_df, input_ids_col, masks_col, labels_by_task, rot_weights, orders, pad_token_id


def _copy_if_resumed(
    run_id: str, target_root: Path, resume_dirs: list[Path]
) -> dict[str, Any] | None:
    target_dir = target_root / run_id
    if is_run_complete(target_dir):
        return read_json(target_dir / "run_manifest.json")
    for src_root in resume_dirs:
        candidate = src_root / run_id
        if is_run_complete(candidate):
            target_dir.mkdir(parents=True, exist_ok=True)
            for fname in (
                "run_manifest.json",
                "val_predictions.parquet",
                "oof_test_predictions.parquet",
            ):
                shutil.copy2(candidate / fname, target_dir / fname)
            return read_json(target_dir / "run_manifest.json")
    return None


def run_fold_experiments(
    fold: int,
    prep_dir: str | Path,
    output_dir: str | Path,
    cfg: ExperimentConfig,
    *,
    conditions: list[str] | None = None,
    seeds: list[int] | None = None,
    resume_dirs: list[str | Path] | None = None,
    repo_root: str | Path | None = None,
    device: torch.device | None = None,
    model_factory: Callable[[ConditionSpec], torch.nn.Module] | None = None,
    progress_callback: Callable[[int, int, dict[str, Any], bool], None] | None = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run (or resume) up to 15 runs for one fold and write ``fold_{k}_manifest.json``."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    res_paths = [Path(p) for p in (resume_dirs or [])]

    folds_df, input_ids_col, masks_col, labels_by_task, rot_weights, orders, pad_id = (
        _load_prepared_arrays(prep_dir)
    )
    fold_info = rot_weights[str(fold)]
    val_idx = folds_df.index[folds_df["fold"] == int(fold_info["val_fold"])].to_numpy(
        dtype=np.int64
    )
    test_idx = folds_df.index[folds_df["fold"] == int(fold_info["test_fold"])].to_numpy(
        dtype=np.int64
    )
    cw_raw = fold_info["class_weights"]

    runs = build_run_matrix(cfg, fold=fold, conditions=conditions, seeds=seeds)
    manifests: list[dict[str, Any]] = []
    n_epochs = int(cfg.training["epochs"])
    fold_t0 = time.perf_counter()
    trained_durations: list[float] = []
    use_fold_bar = bool(show_progress and tqdm is not None)
    progress_path = out_root / f"fold_{fold}_progress.json"

    fold_bar = (
        tqdm(
            total=len(runs),
            desc=f"Fold {fold}",
            unit="run",
            leave=True,
            dynamic_ncols=True,
        )
        if use_fold_bar
        else None
    )
    try:
        for pos, run in enumerate(runs, start=1):
            resumed = _copy_if_resumed(run.run_id, out_root, res_paths)
            is_resumed = resumed is not None
            if is_resumed:
                manifest = resumed
            else:
                if show_progress:
                    rem_before = len(runs) - pos + 1
                    eta_before = (
                        format_duration(
                            (sum(trained_durations) / len(trained_durations)) * rem_before
                        )
                        if trained_durations
                        else "estimating..."
                    )
                    _emit_line(
                        f"▶ [{pos:02d}/{len(runs):02d}] Starting {run.run_id} | "
                        f"fold_eta={eta_before}",
                        use_tqdm=use_fold_bar,
                    )
                epoch_orders = [
                    orders[train_order_key(run.fold, run.seed, e)] for e in range(1, n_epochs + 1)
                ]
                manifest = train_single_run(
                    run,
                    input_ids_col=input_ids_col,
                    masks_col=masks_col,
                    labels_by_task=labels_by_task,
                    meta_df=folds_df[["row_id", "text_id", "group_key"]],
                    epoch_train_orders=epoch_orders,
                    val_indices=val_idx,
                    test_indices=test_idx,
                    class_weights_raw=cw_raw,
                    pad_token_id=pad_id,
                    cfg=cfg,
                    output_dir=out_root,
                    device=device,
                    epochs=n_epochs,
                    model_factory=model_factory,
                    is_smoke_test=False,
                    show_progress=show_progress,
                    run_label=f"[{pos:02d}/{len(runs):02d}] {run.run_id}",
                )
                trained_durations.append(float(manifest["elapsed_sec"]))

            manifests.append(manifest)
            remaining_runs = len(runs) - pos
            avg_sec = sum(trained_durations) / len(trained_durations) if trained_durations else None
            fold_eta_sec = round(avg_sec * remaining_runs, 1) if avg_sec is not None else 0.0
            if remaining_runs == 0:
                fold_eta_sec = 0.0
            eta_utc = (
                (datetime.now(timezone.utc) + timedelta(seconds=fold_eta_sec)).isoformat()
                if remaining_runs > 0 and avg_sec is not None
                else None
            )
            write_json_atomic(
                progress_path,
                {
                    "fold": int(fold),
                    "completed_runs": pos,
                    "total_runs": len(runs),
                    "remaining_runs": remaining_runs,
                    "last_run_id": manifest["run_id"],
                    "last_run_resumed": bool(is_resumed),
                    "last_run_elapsed_sec": float(manifest["elapsed_sec"]),
                    "trained_runs_count": len(trained_durations),
                    "mean_trained_run_sec": round(avg_sec, 2) if avg_sec is not None else None,
                    "fold_elapsed_sec": round(time.perf_counter() - fold_t0, 2),
                    "estimated_remaining_sec": fold_eta_sec,
                    "estimated_finish_utc": eta_utc,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                },
            )
            if fold_bar is not None:
                fold_bar.update(1)
                fold_bar.set_postfix(
                    done=f"{pos}/{len(runs)}",
                    last=format_duration(float(manifest["elapsed_sec"])),
                    eta=format_duration(fold_eta_sec)
                    if avg_sec is not None or remaining_runs == 0
                    else "n/a",
                )
            if progress_callback is not None:
                progress_callback(pos, len(runs), manifest, is_resumed)
    finally:
        if fold_bar is not None:
            fold_bar.close()

    rows = []
    for m in manifests:
        rows.append(
            {
                "run_id": m["run_id"],
                "condition": m["condition"],
                "fold": m["fold"],
                "seed": m["seed"],
                "best_epoch": m["best_epoch"],
                "optimizer_steps": m["optimizer_steps"],
                "overflow_steps": m["overflow_steps"],
                "val_tox_f1": m["val_metrics"].get("toxicity", {}).get("macro_f1"),
                "val_pol_f1": m["val_metrics"].get("polarization", {}).get("macro_f1"),
                "test_tox_f1": m["test_metrics"].get("toxicity", {}).get("macro_f1"),
                "test_pol_f1": m["test_metrics"].get("polarization", {}).get("macro_f1"),
                "elapsed_sec": m["elapsed_sec"],
                "peak_vram_gb": m["peak_vram_gb"],
            }
        )
    summary_df = pd.DataFrame(rows)
    fold_manifest = {
        "fold": int(fold),
        "status": "completed",
        "runs_completed": len(manifests),
        "total_elapsed_sec": round(sum(float(m["elapsed_sec"]) for m in manifests), 2),
        "runtime": collect_runtime_environment(repo_root=repo_root),
        "run_ids": [m["run_id"] for m in manifests],
    }
    write_json_atomic(out_root / f"fold_{fold}_manifest.json", fold_manifest)
    summary_df.to_csv(out_root / f"fold_{fold}_summary.csv", index=False)
    return summary_df, fold_manifest


def _stratified_mini_slice(
    indices: np.ndarray,
    joint_labels: np.ndarray,
    n_rows: int,
    seed: int,
) -> np.ndarray:
    if len(indices) <= n_rows:
        return np.asarray(indices, dtype=np.int64)
    rng = np.random.default_rng(seed)
    sub_labels = joint_labels[indices]
    selected: list[int] = []
    unique_cls = sorted(int(c) for c in np.unique(sub_labels))
    for cls_id in unique_cls:
        pool = indices[sub_labels == cls_id]
        quota = max(1, round(n_rows * len(pool) / len(indices)))
        take = min(quota, len(pool))
        selected.extend(rng.choice(pool, size=take, replace=False).tolist())
    if len(selected) > n_rows:
        selected = rng.choice(selected, size=n_rows, replace=False).tolist()
    elif len(selected) < n_rows:
        remaining = np.setdiff1d(indices, np.asarray(selected, dtype=np.int64))
        extra = rng.choice(
            remaining, size=min(n_rows - len(selected), len(remaining)), replace=False
        )
        selected.extend(extra.tolist())
    return np.asarray(selected, dtype=np.int64)


def run_smoke_test(
    prep_dir: str | Path,
    output_dir: str | Path,
    cfg: ExperimentConfig,
    *,
    repo_root: str | Path | None = None,
    device: torch.device | None = None,
    model_factory: Callable[[ConditionSpec], torch.nn.Module] | None = None,
    show_progress: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run an excluded technical smoke test and extrapolate full 75-run wall-clock time."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    smoke_cfg = cfg.smoke_test
    fold = int(smoke_cfg["fold"])
    seed = int(smoke_cfg["seed"])
    n_train = int(smoke_cfg["train_rows"])
    n_val = int(smoke_cfg["val_rows"])
    n_test = int(smoke_cfg["test_rows"])
    n_epochs = int(smoke_cfg["epochs"])
    cond_names = list(smoke_cfg["conditions"])

    folds_df, input_ids_col, masks_col, labels_by_task, rot_weights, _, pad_id = (
        _load_prepared_arrays(prep_dir)
    )
    joint = folds_df["joint_label"].to_numpy(dtype=np.int64)
    fold_info = rot_weights[str(fold)]
    full_train = folds_df.index[folds_df["fold"].isin(fold_info["train_folds"])].to_numpy(
        dtype=np.int64
    )
    full_val = folds_df.index[folds_df["fold"] == int(fold_info["val_fold"])].to_numpy(
        dtype=np.int64
    )
    full_test = folds_df.index[folds_df["fold"] == int(fold_info["test_fold"])].to_numpy(
        dtype=np.int64
    )

    mini_train = _stratified_mini_slice(full_train, joint, n_train, seed)
    mini_val = _stratified_mini_slice(full_val, joint, n_val, seed + 1)
    mini_test = _stratified_mini_slice(full_test, joint, n_test, seed + 2)

    runs = build_run_matrix(cfg, fold=fold, conditions=cond_names, seeds=[seed])
    cw_raw = fold_info["class_weights"]
    manifests = []
    use_smoke_bar = bool(show_progress and tqdm is not None)
    smoke_bar = (
        tqdm(total=len(runs), desc="Smoke test", unit="run", leave=True, dynamic_ncols=True)
        if use_smoke_bar
        else None
    )
    try:
        for pos, run in enumerate(runs, start=1):
            rng = np.random.default_rng(np.random.SeedSequence([seed, fold, 1]))
            epoch_orders = [rng.permutation(mini_train).astype(np.int32) for _ in range(n_epochs)]
            m = train_single_run(
                run,
                input_ids_col=input_ids_col,
                masks_col=masks_col,
                labels_by_task=labels_by_task,
                meta_df=folds_df[["row_id", "text_id", "group_key"]],
                epoch_train_orders=epoch_orders,
                val_indices=mini_val,
                test_indices=mini_test,
                class_weights_raw=cw_raw,
                pad_token_id=pad_id,
                cfg=cfg,
                output_dir=out_root / "runs",
                device=device,
                epochs=n_epochs,
                model_factory=model_factory,
                is_smoke_test=True,
                show_progress=show_progress,
                run_label=f"[smoke {pos}/{len(runs)}] {run.condition.name}",
            )
            manifests.append(m)
            if smoke_bar is not None:
                smoke_bar.update(1)
    finally:
        if smoke_bar is not None:
            smoke_bar.close()

    full_steps = int(cfg.training["total_training_steps"])
    est_rows = []
    for m in manifests:
        steps = max(int(m["planned_total_steps"]), 1)
        sec_per_step = float(m["elapsed_sec"]) / steps
        est_run_min = (sec_per_step * full_steps) / 60.0
        est_rows.append(
            {
                "condition": m["condition"],
                "smoke_steps": steps,
                "smoke_elapsed_sec": m["elapsed_sec"],
                "overflow_steps": m["overflow_steps"],
                "peak_vram_gb": m["peak_vram_gb"],
                "sec_per_effective_step": round(sec_per_step, 3),
                "est_full_run_min": round(est_run_min, 1),
            }
        )
    df = pd.DataFrame(est_rows)
    mean_run_min = float(df["est_full_run_min"].mean())
    report = {
        "smoke_test": True,
        "included_in_results": False,
        "fold": fold,
        "seed": seed,
        "train_rows": int(len(mini_train)),
        "val_rows": int(len(mini_val)),
        "test_rows": int(len(mini_test)),
        "epochs": n_epochs,
        "estimated_full_run_min": round(mean_run_min, 1),
        "estimated_fold_15_runs_hours": round((mean_run_min * 15) / 60.0, 2),
        "estimated_total_75_runs_hours": round((mean_run_min * 75) / 60.0, 2),
        "runs": est_rows,
        "runtime": collect_runtime_environment(repo_root=repo_root),
    }
    write_json_atomic(out_root / "smoke_report.json", report)
    df.to_csv(out_root / "smoke_summary.csv", index=False)
    return df, report
