"""Model architecture, exact Eq. 8–10 gradients, overflow handling, and mini run tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from transformers import BertConfig, BertModel

from indodiscourse_mtl.config import ConditionSpec, RunSpec, load_config
from indodiscourse_mtl.loss import compute_effective_batch_denominators, compute_microbatch_loss
from indodiscourse_mtl.metrics import predict_from_logits
from indodiscourse_mtl.model import IndoBERTweetClassifier
from indodiscourse_mtl.training import (
    format_duration,
    is_run_complete,
    partition_effective_batches,
    run_fold_experiments,
    train_single_run,
)
from indodiscourse_mtl.utils import read_json, sha256_file, write_json_atomic


def _tiny_model(tasks: tuple[str, ...]) -> IndoBERTweetClassifier:
    cfg = BertConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    encoder = BertModel(cfg, add_pooling_layer=False)
    return IndoBERTweetClassifier(encoder=encoder, tasks=tasks, dropout=0.0)


def test_model_has_no_pooler_and_runs_without_token_type_ids() -> None:
    model = _tiny_model(("toxicity", "polarization"))
    assert getattr(model.encoder, "pooler", None) is None
    ids = torch.randint(1, 50, (3, 12))
    mask = torch.ones_like(ids)
    out = model(input_ids=ids, attention_mask=mask)
    assert set(out.keys()) == {"toxicity", "polarization"}
    assert out["toxicity"].shape == (3, 2)
    assert out["polarization"].shape == (3, 2)


def test_prediction_tie_resolves_to_zero() -> None:
    probs, preds = predict_from_logits([[0.5, 0.5], [1.0, 2.0], [2.0, 1.0]])
    assert probs.shape == (3, 2)
    assert preds.tolist() == [0, 1, 0]


def test_effective_batch_accumulated_weighted_ce_matches_full_batch() -> None:
    torch.manual_seed(0)
    # Test 17 rows -> window 1 (16 rows = 8 microbatches of 2) and uneven closing batch (1 row).
    input_ids = torch.randint(1, 50, (17, 10))
    attn_mask = torch.ones_like(input_ids)
    targets = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1], dtype=torch.long)
    weights = torch.tensor([0.65, 3.8], dtype=torch.float32)
    cond = ConditionSpec(name="stl_toxicity", kind="stl", tasks=("toxicity",))

    windows = partition_effective_batches(np.arange(17), microbatch_size=2, grad_accum_steps=8)
    assert len(windows) == 2
    assert len(windows[0]) == 8
    assert len(windows[1]) == 1 and len(windows[1][0]) == 1

    model = _tiny_model(("toxicity",))
    for w_idx, window in enumerate(windows):
        # Full-batch reference gradient
        all_idx = np.concatenate(window)
        model.zero_grad(set_to_none=True)
        full_logits = model(input_ids[all_idx], attn_mask[all_idx])["toxicity"].float()
        ref_loss = F.cross_entropy(full_logits, targets[all_idx], weight=weights, reduction="mean")
        ref_loss.backward()
        ref_grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

        # Microbatch-accumulated Eq. (8) gradient
        model.zero_grad(set_to_none=True)
        denoms = compute_effective_batch_denominators(
            {"toxicity": targets[all_idx]}, {"toxicity": weights}
        )
        for mb in window:
            mb_logits = model(input_ids[mb], attn_mask[mb])
            mb_loss, _ = compute_microbatch_loss(
                mb_logits,
                {"toxicity": targets[mb]},
                {"toxicity": weights},
                denoms,
                cond,
            )
            mb_loss.backward()
        acc_grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

        assert len(ref_grads) == len(acc_grads)
        for rg, ag in zip(ref_grads, acc_grads):
            assert torch.allclose(rg, ag, atol=1e-5, rtol=1e-5), f"Window {w_idx} gradient mismatch"


def test_mtl_head_gradient_isolation_and_encoder_weighted_sum() -> None:
    torch.manual_seed(1)
    model = _tiny_model(("toxicity", "polarization"))
    ids = torch.randint(1, 50, (4, 8))
    mask = torch.ones_like(ids)
    y_t = torch.tensor([0, 1, 0, 0], dtype=torch.long)
    y_p = torch.tensor([1, 0, 0, 1], dtype=torch.long)
    cw = {
        "toxicity": torch.tensor([0.6, 4.0], dtype=torch.float32),
        "polarization": torch.tensor([0.7, 2.5], dtype=torch.float32),
    }
    denoms = compute_effective_batch_denominators({"toxicity": y_t, "polarization": y_p}, cw)

    # Pure toxicity loss -> zero grad on polarization head
    model.zero_grad(set_to_none=True)
    out = model(ids, mask)
    lt, _ = compute_microbatch_loss(
        out, {"toxicity": y_t}, cw, denoms, ConditionSpec("stl_toxicity", "stl", ("toxicity",))
    )
    lt.backward()
    for p in model.heads["polarization"].parameters():
        assert p.grad is None
    tox_enc = [p.grad.detach().clone() for p in model.encoder.parameters() if p.grad is not None]

    # Pure polarization loss -> zero grad on toxicity head
    model.zero_grad(set_to_none=True)
    out = model(ids, mask)
    lp, _ = compute_microbatch_loss(
        out,
        {"polarization": y_p},
        cw,
        denoms,
        ConditionSpec("stl_polarization", "stl", ("polarization",)),
    )
    lp.backward()
    for p in model.heads["toxicity"].parameters():
        assert p.grad is None
    pol_enc = [p.grad.detach().clone() for p in model.encoder.parameters() if p.grad is not None]

    # Combined MTL loss with lambda=0.7 -> exact weighted sum on shared encoder
    cond = ConditionSpec("mtl_lambda_07", "mtl", ("toxicity", "polarization"), lambda_tox=0.7)
    model.zero_grad(set_to_none=True)
    out = model(ids, mask)
    l_mtl, _ = compute_microbatch_loss(
        out, {"toxicity": y_t, "polarization": y_p}, cw, denoms, cond
    )
    l_mtl.backward()
    mtl_enc = [p.grad.detach().clone() for p in model.encoder.parameters() if p.grad is not None]

    for gt, gp, gm in zip(tox_enc, pol_enc, mtl_enc):
        assert torch.allclose(gm, 0.7 * gt + 0.3 * gp, atol=1e-5, rtol=1e-5)


def test_overflow_skips_update_and_holds_lr_scheduler(tmp_path: Path) -> None:
    cfg = load_config()
    input_ids_col = [[1, 2, 3, 4, 5] for _ in range(18)]
    masks_col = [[1, 1, 1, 1, 1] for _ in range(18)]
    labels = {
        "toxicity": np.array([0, 1] * 9, dtype=np.int64),
        "polarization": np.array([0, 0, 1, 1, 0, 1] * 3, dtype=np.int64),
    }
    meta_df = pd.DataFrame(
        {
            "row_id": np.arange(18, dtype=np.int64),
            "text_id": [f"t-{i}" for i in range(18)],
            "group_key": [f"g-{i}" for i in range(18)],
        }
    )
    run = RunSpec(
        condition=ConditionSpec(
            "mtl_lambda_05", "mtl", ("toxicity", "polarization"), lambda_tox=0.5
        ),
        fold=1,
        seed=42,
    )

    def inject_inf_once(model: torch.nn.Module, window_idx: int) -> None:
        if window_idx == 0:
            first_param = next(model.parameters())
            first_param.grad = torch.full_like(first_param, float("inf"))

    manifest = train_single_run(
        run,
        input_ids_col=input_ids_col,
        masks_col=masks_col,
        labels_by_task=labels,
        meta_df=meta_df,
        epoch_train_orders=[np.arange(18, dtype=np.int32)],
        val_indices=np.arange(6, dtype=np.int64),
        test_indices=np.arange(6, 12, dtype=np.int64),
        class_weights_raw={"toxicity": [1.0, 1.0], "polarization": [1.0, 1.0]},
        pad_token_id=0,
        cfg=cfg,
        output_dir=tmp_path,
        device=torch.device("cpu"),
        epochs=1,
        model_factory=lambda c: _tiny_model(c.tasks),
        grad_hook_before_step=inject_inf_once,
    )
    # 18 rows with effective batch 16 -> 2 windows; window 0 overflows, window 1 steps.
    assert manifest["planned_total_steps"] == 2
    assert manifest["overflow_steps"] == 1
    assert manifest["optimizer_steps"] == 1
    # Because LR scheduler was held on window 0, after 1 valid step LR = lr_0 * (1 - 1/2).
    assert manifest["epoch_history"][0]["lr_after_epoch"] == pytest.approx(5e-5 * 0.5)
    assert is_run_complete(tmp_path / run.run_id)


def test_format_duration_helper() -> None:
    assert format_duration(0) == "0s"
    assert format_duration(45.2) == "45s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3900) == "1h 05m"


def test_progress_tracking_and_fold_progress_json(tmp_path: Path) -> None:
    cfg = load_config()
    small_raw = {
        **cfg.raw,
        "training": {**cfg.training, "epochs": 1},
    }
    small_cfg = type(cfg)(raw=small_raw, source_path=cfg.source_path)

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    n_rows = 20
    folds_df = pd.DataFrame(
        {
            "row_id": np.arange(n_rows, dtype=np.int64),
            "text_id": [f"t-{i}" for i in range(n_rows)],
            "text": [f"sample text {i}" for i in range(n_rows)],
            "toxicity_label": np.array([0, 1] * 10, dtype=np.int64),
            "polarized_label": np.array([0, 0, 1, 1] * 5, dtype=np.int64),
            "joint_label": np.array([0, 2, 1, 3] * 5, dtype=np.int64),
            "group_key": [f"g-{i}" for i in range(n_rows)],
            "fold": np.array([1, 2, 3, 4, 5] * 4, dtype=np.int64),
        }
    )
    tokens_df = pd.DataFrame(
        {
            "row_id": np.arange(n_rows, dtype=np.int64),
            "input_ids": [[1, 2, 3, 4] for _ in range(n_rows)],
            "attention_mask": [[1, 1, 1, 1] for _ in range(n_rows)],
            "token_length": np.full(n_rows, 4, dtype=np.int32),
            "is_truncated": np.zeros(n_rows, dtype=np.int8),
        }
    )
    rot_weights = {
        "1": {
            "fold": 1,
            "test_fold": 1,
            "val_fold": 2,
            "train_folds": [3, 4, 5],
            "train_rows": 12,
            "val_rows": 4,
            "test_rows": 4,
            "class_weights": {"toxicity": [1.0, 1.0], "polarization": [1.0, 1.0]},
        }
    }
    train_idx = folds_df.index[folds_df["fold"].isin([3, 4, 5])].to_numpy(dtype=np.int32)
    orders = {"fold1_seed42_epoch1": train_idx}

    folds_df.to_parquet(prep_dir / "sample.parquet", index=False)
    folds_df.to_parquet(prep_dir / "fold_assignments.parquet", index=False)
    write_json_atomic(prep_dir / "rotation_and_weights.json", rot_weights)
    np.savez_compressed(prep_dir / "train_orders.npz", **orders)
    tokens_df.to_parquet(prep_dir / "tokenized_inputs.parquet", index=False)

    artifacts = {}
    for name in (
        "sample.parquet",
        "fold_assignments.parquet",
        "rotation_and_weights.json",
        "train_orders.npz",
        "tokenized_inputs.parquet",
    ):
        artifacts[name] = {"sha256": sha256_file(prep_dir / name)}

    write_json_atomic(
        prep_dir / "prep_manifest.json",
        {
            "status": "ready",
            "expected_rows": n_rows,
            "tokenization": {"pad_token_id": 0},
            "artifacts": artifacts,
        },
    )

    out_dir = tmp_path / "fold_1"
    callback_calls: list[tuple[int, int, str, bool]] = []
    summary_df, fold_manifest = run_fold_experiments(
        fold=1,
        prep_dir=prep_dir,
        output_dir=out_dir,
        cfg=small_cfg,
        conditions=["stl_toxicity", "mtl_lambda_05"],
        seeds=[42],
        device=torch.device("cpu"),
        model_factory=lambda c: _tiny_model(c.tasks),
        progress_callback=lambda i, t, m, r: callback_calls.append((i, t, m["run_id"], r)),
        show_progress=True,
    )
    assert len(summary_df) == 2
    assert fold_manifest["runs_completed"] == 2
    assert len(callback_calls) == 2
    assert callback_calls[0][:2] == (1, 2)
    assert callback_calls[1][:2] == (2, 2)

    prog = read_json(out_dir / "fold_1_progress.json")
    assert prog["fold"] == 1
    assert prog["completed_runs"] == 2
    assert prog["total_runs"] == 2
    assert prog["remaining_runs"] == 0
    assert prog["estimated_remaining_sec"] == 0.0
    assert prog["trained_runs_count"] == 2
    assert prog["mean_trained_run_sec"] is not None
