# Reproducibility Record

## Single Source of Truth

The authoritative specification is
`skripsi-indodiscourse/proposal/chapters/bab3-metodologi.tex` (revised
23 December 2026), mirrored verbatim in `config/experiment.toml`. Every Kaggle
notebook resolves and logs the exact Git commit SHA of this repository, the
pinned Hugging Face dataset and model revisions, Python/library versions, GPU
hardware, and file SHA-256 digests.

## Determinism and Seeding

- **Fold split:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`
  stratified on `joint_label = toxicity * 2 + polarized`, grouped by `group_key`.
- **Shared training order:** 45 pre-generated permutations (`fold 1..5 × seed
  {42,43,44} × epoch 1..3`) created with `np.random.SeedSequence([seed, fold,
  epoch])` and saved in `train_orders.npz`. All 5 conditions share the exact
  same sequence for a given `(fold, seed, epoch)`.
- **Training RNG:** `seed_everything(seed)` seeds Python `random`, NumPy, and
  PyTorch/CUDA with `cudnn.deterministic=True` and `cudnn.benchmark=False`.
- **Evaluation:** FP32 logits, `model.eval()`, `torch.no_grad()`, exact tie
  (`p_0 == p_1`) resolved deterministically to class `0`.
- **Bootstrap:** `np.random.default_rng(42)` iterating outer loop
  `b = 1..10,000`, inner loop `k = 1..5` over sorted unique `group_key`
  clusters (Algorithm 2).

## Numerical Fidelity

- **Effective-batch weighted CE loss (Eq. 8–9):** Precomputes
  `D_{t,W} = sum_{i in W} w_{t, y_{i,t}}` across the entire effective batch
  window `W` (up to 16 rows) in FP32 before iterating microbatches of size 2.
  Forward/backward uses FP16 autocast on CUDA; loss computation stays in FP32.
- **Overflow protection:** After `scaler.unscale_(optimizer)`, finite gradient
  checks guard `clip_grad_norm_(1.0)`, `scaler.step(optimizer)`, and
  `scheduler.step()`. On overflow, the optimizer update is skipped, scale is
  reduced, `overflow_steps` increments, and the linear LR schedule is held.
- **Architecture:** `AutoModel.from_pretrained(..., add_pooling_layer=False)`,
  raw `last_hidden_state[:, 0, :]` `[CLS]` vector, no `token_type_ids`, and
  independent `Dropout(0.1) -> Linear(768, 2)` heads so cross-task head
  gradients remain strictly zero.

## Artifact Integrity and Resumability

- Stage `02-prepare-data-splits` writes `prep_manifest.json` with SHA-256
  digests for all 5 handoff files (`sample.parquet`, `fold_assignments.parquet`,
  `rotation_and_weights.json`, `train_orders.npz`, `tokenized_inputs.parquet`).
  Every downstream notebook calls `verify_prepared_artifacts()` before running.
- Each completed run writes `val_predictions.parquet`,
  `oof_test_predictions.parquet`, and `run_manifest.json` (containing full TOML
  config, optimizer/overflow counts, per-epoch history, VRAM, elapsed time, and
  parquet SHA-256 digests). Model weights are deleted immediately after OOF
  predictions are saved.
- `is_run_complete()` checks manifest status and both parquet hashes so fold
  notebooks can safely resume from completed-run boundaries via
  `RESUME_FROM_DIRS`.
- Stage `05-eval-analysis` verifies 75/75 completed non-smoke runs and exact
  24,855-row non-overlapping OOF coverage per `(condition, seed)` before
  computing results.
