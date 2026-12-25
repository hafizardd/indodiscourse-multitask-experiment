# Experiment Plan and Kaggle Execution Schedule

Aligned with the revised thesis proposal (23 December 2026).

## Experimental Matrix

| Dimension | Values | Count |
|---|---|---:|
| Conditions | `stl_toxicity`, `stl_polarization`, `mtl_lambda_03`, `mtl_lambda_05`, `mtl_lambda_07` | 5 |
| Folds (`StratifiedGroupKFold`, seed 42) | 1, 2, 3, 4, 5 (cyclic 3 train / 1 val / 1 test) | 5 |
| Training seeds | 42, 43, 44 | 3 |
| **Total main runs** | `5 × 5 × 3` (30 STL + 45 MTL) | **75** |

## Cyclic 3/1/1 Fold Rotation (Table 5)

| Round (`k`) | Train Folds (14,913 rows) | Val Fold (4,971 rows) | Test Fold (4,971 rows) |
|---:|---|---:|---:|
| 1 | `{3, 4, 5}` | 2 | 1 |
| 2 | `{1, 4, 5}` | 3 | 2 |
| 3 | `{1, 2, 5}` | 4 | 3 |
| 4 | `{1, 2, 3}` | 5 | 4 |
| 5 | `{2, 3, 4}` | 1 | 5 |

Class weights `w_{t,c}^{(k)} = N_t^{(k)} / (2 N_{t,c}^{(k)})` are computed
strictly from the 3-fold training split of round `k` and shared identically by
STL and all three MTL `λ` values.

## Training Hyperparameters

- Optimizer: AdamW (`lr=5e-5`, `weight_decay=0.01`, `betas=(0.9, 0.999)`, `eps=1e-8`)
- Schedule: linear decay to 0, `warmup_steps=0`, `U = 2,799` steps (933/epoch × 3 epochs)
- Batching: `microbatch_size=2`, `gradient_accumulation_steps=8`, `effective_batch_size=16`
  (932 full effective batches + 1 closing batch of 1 row per epoch)
- Mixed precision: FP16 forward/backward, FP32 loss and evaluation, `GradScaler`,
  `max_grad_norm=1.0`
- Best checkpoint criterion per epoch: STL = `val_macro_f1[task]`;
  MTL = `0.5 * (val_macro_f1["toxicity"] + val_macro_f1["polarization"])` (all `λ`)
- Loss: `L_MTL(λ) = λ * L_tox + (1 - λ) * L_pol`, `λ ∈ {0.3, 0.5, 0.7}`

## Evaluation and Statistical Testing

1. **Per-fold `λ*_k` selection (Eq. 11):** Choose `λ` maximizing 3-seed mean
   validation macro-F1 averaged equally across both tasks. Exact tie priority:
   `0.5 → 0.7 → 0.3`. The test set is never touched.
2. **Descriptive metrics:** Mean and SD over 15 `(fold, seed)` pairs for all 5
   conditions plus `mtl_selected` (`λ*_k`), reporting macro-F1, macro precision,
   macro recall, and per-class F1 (`zero_division=0`).
3. **Paired comparison (Eq. 12):** `Δ_{k,s,t} = F1_MTL(λ*_k) − F1_STL(t)` for
   the 15 matched pairs per task.
4. **Paired cluster bootstrap (Alg. 2):** `B = 10,000` resamples (`seed=42`)
   sampling `M_k` unique `group_key` clusters with replacement within each test
   fold `k`. 95% percentile CI `[L_t, U_t]`:
   - `L_t > 0` → `positive_transfer`
   - `U_t < 0` → `negative_transfer`
   - `L_t ≤ 0 ≤ U_t` → `inconclusive`
5. **OOF confusion matrices & 4-quadrant error analysis:** Concatenated
   24,855-row predictions per seed, summarized as per-seed values and 3-seed
   mean so observations are never triple-counted.

## Kaggle GPU Quota Planning

Rough initial budget (refine using `03-smoke-test` output `smoke_report.json`):
- **Single run (2,799 steps, T4/P100 FP16):** ~10–16 minutes.
- **One fold kernel (15 runs):** ~2.5–4.0 hours (comfortably inside a single
  Kaggle session cap).
- **All 5 fold kernels (75 runs):** ~12.5–20 hours total (fits within one week
  of Kaggle's 30 h/week GPU quota, or split comfortably across 2 days).

Because each fold lives in its own kernel (`04-train-fold1` .. `04-train-fold5`),
outputs never overwrite each other, and `05-eval-analysis` attaches all 5 kernel
outputs directly via `kernel_sources`.
