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
    is_run_complete,
    partition_effective_batches,
    train_single_run,
)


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
