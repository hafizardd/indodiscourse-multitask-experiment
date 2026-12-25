# Dataset and Model Access

## IndoDiscourse Source

Use only the canonical JSONL file from the public Hugging Face repository
[Exqrch/IndoDiscourse](https://huggingface.co/datasets/Exqrch/IndoDiscourse):

- **Configuration:** `main`
- **Revision:** `8af8c0f00b05633c05cc41fbd7650178ababc892`
- **File:** `indotoxic2024_annotated_data_v2_final.jsonl`
- **SHA-256:** `94bb43546f5040a606a8d842694b7d490df043051377a6580e1e95ad2c7334e7`
- **Expected source rows:** 28,448

Do **not** load the separate 29-row `annotator` configuration or any
demographics. Note that `28,448 + 29 = 28,477` explains the aggregate count on
the dataset page and paper. Notebooks download only the pinned `main` JSONL into
`/tmp` (or read a SHA-verified local snapshot in `data/raw/`, which is
gitignored). No Hugging Face token is required.

## Authoritative Sample Selection (Chapter III, 23 Dec 2026)

1. Strict schema validation across all 14 expected columns. Vote entries in
   `toxicity` and `polarized` must be `'0'`/`'1'` (or `0`/`1`, rejecting
   booleans) with length equal to `len(annotators_id)`. `text` must be
   `str | None`. Any structural violation blocks artifact generation.
2. Strict-majority voting per task (`c1 > m/2` → 1, `c0 > m/2` → 0, else tie).
   Exclude any row where either task is tied.
3. Exclude any row where `text` is `None`, empty `""`, or whitespace-only
   (at the pinned revision, row index `10295` has `text=None` and label `(0,0)`).
4. Retain `is_noise_or_spam_text` rows (1,362 paired rows) and duplicate rows
   that pass selection.
5. Normalize `group_key` via `NFKC → casefold → strip → collapse whitespace`
   solely for splitting and paired cluster bootstrap. Keep original `text`
   completely untouched for model input.

Verified counts on the pinned snapshot:

| Stage | Rows |
|---|---:|
| Raw `main` JSONL | 28,448 |
| Toxicity resolved (0: 24,453 / 1: 2,156 / tie: 1,839) | 26,609 |
| Polarization resolved (0: 21,906 / 1: 3,811 / tie: 2,731) | 25,717 |
| Paired before missing-text check | 24,856 |
| Final paired sample (row `10295` excluded) | **24,855** |
| Unique `group_key` clusters | **23,040** |
| Joint labels `(0,0) / (0,1) / (1,0) / (1,1)` | 20,436 / 2,591 / 933 / 895 |
| Single-annotator / multi-annotator rows | 15,747 / 9,108 |

## IndoBERTweet Backbone and Tokenizer

Both tokenization and fine-tuning pin
[indolem/indobertweet-base-uncased](https://huggingface.co/indolem/indobertweet-base-uncased)
at revision `32e28c05b47e33b6675d2670a1745c50a65e987a`. Model terms are separate
from this repository's MIT license.

## Privacy and Responsible Use

Do **not** create a public Kaggle Dataset mirror and do **not** commit raw text,
processed parquets, token arrays, or run predictions to GitHub. Keep all
Kaggle kernels and their outputs private. Notebook `01-eda` exports aggregate
summaries and figures only (masking `0 < count < 10`). Review IndoDiscourse's
license and responsible-use terms together before sharing any derived artifact.
