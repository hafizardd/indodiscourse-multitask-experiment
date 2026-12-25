# Kaggle Notebook Workflow

All 9 notebooks are generated reproducibly by
[`../scripts/generate_notebooks.py`](../scripts/generate_notebooks.py). Every
notebook clones or imports `src/indodiscourse_mtl/` cleanly, keeps
`is_private = "true"` and `enable_internet = "true"`, and contains zero saved
outputs in Git.

## Pipeline Stages and DAG

| Stage | Folder | Hardware | `kernel_sources` | Output |
|---|---|---|---|---|
| 1 | `01-eda` | CPU | none | Aggregate reports, CSV tables, 6 PNGs |
| 2 | `02-prepare-data-splits` | CPU | none | Private `prepared/` artifacts, `prep_manifest.json`, 6 PNGs |
| 3 | `03-smoke-test` | GPU | `02-prepare-data-splits` | `smoke_report.json` (excluded from results) |
| 4a–4e | `04-train-fold1` .. `04-train-fold5` | GPU | `02-prepare-data-splits` | 15 completed runs/fold (OOF + val parquets, manifests, plots) |
| 5 | `05-eval-analysis` | CPU | `02-prepare-data-splits` + all 5 fold kernels | `λ*_k`, OOF tables, bootstrap 95% CI, CMs, quadrant error analysis, 5 PNGs |

## Push and Run Commands (from repo root)

First ensure your changes are merged to `main` (or temporarily update
`REPO_REF` in the notebook bootstrap cell if testing a branch):

```bash
kaggle kernels push -p notebooks/01-eda
kaggle kernels push -p notebooks/02-prepare-data-splits
# Wait for 02-prepare-data-splits to finish successfully before pushing 03 and 04:
kaggle kernels push -p notebooks/03-smoke-test
# Review smoke_report.json runtime estimate, then run the 5 fold kernels:
kaggle kernels push -p notebooks/04-train-fold1
kaggle kernels push -p notebooks/04-train-fold2
kaggle kernels push -p notebooks/04-train-fold3
kaggle kernels push -p notebooks/04-train-fold4
kaggle kernels push -p notebooks/04-train-fold5
# After all 5 fold kernels complete:
kaggle kernels push -p notebooks/05-eval-analysis
```

## Partial Runs and Resuming

Inside any `04-train-fold{k}` notebook, edit the parameter cell if a run hits a
session limit:

```python
FOLD = 1
CONDITIONS_FILTER = ["mtl_lambda_03", "mtl_lambda_05", "mtl_lambda_07"]
SEEDS_FILTER = None
RESUME_FROM_DIRS = ["/kaggle/input/<previous-run-output>"]
```

Already-completed runs verified by `is_run_complete()` (matching SHA-256) are
copied and skipped automatically.

## Privacy Rules

- Do **not** publish any Kaggle kernel or output publicly.
- Do **not** create a Kaggle Dataset mirror of IndoDiscourse or derived arrays.
- Do **not** commit notebook outputs, parquets, token arrays, checkpoints, or
  raw JSONL snapshots to GitHub.
