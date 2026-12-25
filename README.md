# IndoDiscourse Multi-Task Experiment

Reproducible Kaggle experiment comparing single-task learning (STL) and
weighted multi-task learning (MTL) IndoBERTweet models for toxicity and
polarization detection on IndoDiscourse, aligned with the revised thesis
proposal (Chapter III, 23 December 2026).

**Status:** Modular Python package (`src/indodiscourse_mtl/`), single-source
configuration (`config/experiment.toml`), 9 private Kaggle notebooks, and unit
tests are ready for Kaggle execution. No raw data, model weights, or run
outputs are committed to this repository.

## Experiment Summary (75 Main Runs)

- **Source data:** `Exqrch/IndoDiscourse` (`main` configuration, pinned revision
  `8af8c0f00b05633c05cc41fbd7650178ababc892`, 28,448 rows, verified SHA-256).
- **Sample selection:** Strict majority per task; exclude rows with ties in
  either task or `null`/empty/whitespace-only text (row `10295`). Noise/spam
  (1,362 rows) and duplicates are retained. Yields **24,855** paired examples
  across **23,040** unique normalized `group_key` clusters.
- **Model:** Full-model fine-tuning of `indolem/indobertweet-base-uncased`
  (`32e28c05b47e33b6675d2670a1745c50a65e987a`) with `add_pooling_layer=False`,
  raw `[CLS]` vector (`last_hidden_state[:, 0, :]`), no `token_type_ids`, and
  separate `Dropout(0.1) -> Linear(768, 2)` head(s).
- **Conditions (5):** `stl_toxicity`, `stl_polarization`, `mtl_lambda_03`
  (λ = 0.3), `mtl_lambda_05` (λ = 0.5), and `mtl_lambda_07` (λ = 0.7).
- **Split & rotation:** 5-fold `StratifiedGroupKFold(shuffle=True, random_state=42)`
  on joint label pair and `group_key`. Cyclic rotation per round `k = 1..5`:
  test = fold `k` (4,971), validation = fold `(k % 5) + 1` (4,971), train =
  remaining 3 folds (14,913).
- **Training grid:** 5 conditions × 5 folds × 3 seeds (`42, 43, 44`) = **75**
  runs (3 epochs, `U = 2,799` steps, microbatch 2 × grad accum 8 = effective
  batch 16, FP16 forward/backward, FP32 effective-batch class-weight normalized
  CE loss, AdamW `lr=5e-5`, linear decay with 0 warmup, `GradScaler`,
  `max_norm=1.0`, best validation checkpoint per epoch).
- **Evaluation:** Per-fold validation-only selection of `λ*_k` (tie-break
  `0.5 → 0.7 → 0.3`), 15-pair OOF macro-F1 deltas `MTL(λ*_k) − STL`, 10,000-resample
  paired cluster bootstrap 95% CI per task (`seed=42`), 24,855-row confusion
  matrices, and 4-quadrant error analysis (per-seed then 3-seed mean).

Full parameters live in [`config/experiment.toml`](config/experiment.toml). See
[`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md) for the full design and
Kaggle quota schedule.

## Repository Layout

```text
config/experiment.toml        Single source of truth for all Bab III settings
src/indodiscourse_mtl/        Modular Python package (data, eda, splits, model, loss, training, evaluation)
scripts/generate_notebooks.py Reproducible nbformat generator (--check supported for CI)
notebooks/                    9 private Kaggle notebooks (01-eda .. 05-eval-analysis)
tests/                        Unit, gradient, bootstrap, real-snapshot, and scaffold tests
docs/                         Data, reproducibility, and experiment-plan documentation
```

## Kaggle Workflow

See [`notebooks/README.md`](notebooks/README.md) for exact `kaggle kernels push`
commands, execution DAG, and private output handoff. All Kaggle kernels keep
`is_private = "true"` and `enable_internet = "true"`. Raw data is cached in
`/tmp` and never republished as a Kaggle Dataset mirror.

## Local Development & Verification

```bash
python -m pip install -e ".[dev]"
ruff check src tests scripts
python scripts/generate_notebooks.py --check
pytest -v
```

Use GitHub Flow: branch from `main`, keep commits focused (Conventional Commits
in English), open a Pull Request, wait for `validate-scaffold` CI to pass, and
merge via **Rebase and merge**. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Citation & License

The MIT license applies only to original code in this repository and does not
alter the terms for IndoDiscourse or IndoBERTweet. Cite both the original paper
and dataset page; see [`CITATION.cff`](CITATION.cff) and
[`docs/DATA.md`](docs/DATA.md).
