"""Pinned IndoBERTweet tokenization and prepared-artifact integrity verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from indodiscourse_mtl.config import ExperimentConfig
from indodiscourse_mtl.utils import read_json, sha256_file

REQUIRED_PREPARED_FILES: tuple[str, ...] = (
    "sample.parquet",
    "fold_assignments.parquet",
    "rotation_and_weights.json",
    "train_orders.npz",
    "tokenized_inputs.parquet",
)


def load_pinned_tokenizer(cfg: ExperimentConfig) -> Any:
    """Load the pinned ``indolem/indobertweet-base-uncased`` tokenizer."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        cfg.model["repo_id"],
        revision=cfg.model["revision"],
    )


def tokenize_sample_texts(
    sample_df: pd.DataFrame,
    tokenizer: Any,
    max_length: int = 512,
    batch_size: int = 512,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tokenize original text untouched without static padding or ``token_type_ids``."""
    ordered = sample_df.sort_values("row_id").reset_index(drop=True)
    texts = ordered["text"].tolist()

    all_input_ids: list[list[int]] = []
    all_masks: list[list[int]] = []
    all_lengths: list[int] = []
    all_truncated: list[int] = []

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        untruncated = tokenizer(
            chunk,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        encoded = tokenizer(
            chunk,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        for raw_ids, ids, mask in zip(
            untruncated["input_ids"], encoded["input_ids"], encoded["attention_mask"]
        ):
            all_input_ids.append([int(x) for x in ids])
            all_masks.append([int(x) for x in mask])
            all_lengths.append(len(ids))
            all_truncated.append(int(len(raw_ids) > max_length))

    tokens_df = pd.DataFrame(
        {
            "row_id": ordered["row_id"].to_numpy(dtype=np.int64),
            "input_ids": all_input_ids,
            "attention_mask": all_masks,
            "token_length": np.asarray(all_lengths, dtype=np.int32),
            "is_truncated": np.asarray(all_truncated, dtype=np.int8),
        }
    )

    arr_len = tokens_df["token_length"].to_numpy()
    report = {
        "rows": int(len(tokens_df)),
        "max_length": int(max_length),
        "pad_token_id": int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0,
        "truncated_rows": int(tokens_df["is_truncated"].sum()),
        "truncated_pct": round(100.0 * float(tokens_df["is_truncated"].mean()), 2),
        "min_tokens": int(arr_len.min()) if len(arr_len) else 0,
        "median_tokens": float(np.median(arr_len)) if len(arr_len) else 0.0,
        "mean_tokens": round(float(arr_len.mean()), 2) if len(arr_len) else 0.0,
        "max_tokens": int(arr_len.max()) if len(arr_len) else 0,
        "padding": False,
        "pass_token_type_ids": False,
    }
    return tokens_df, report


def verify_prepared_artifacts(prep_dir: str | Path) -> dict[str, Any]:
    """Validate ``prep_manifest.json``, file SHA-256 digests, row counts, and alignment."""
    root = Path(prep_dir)
    manifest_path = root / "prep_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing prep_manifest.json in {root}")

    manifest = read_json(manifest_path)
    if manifest.get("status") != "ready":
        raise ValueError(f"Prepared manifest is not ready: status={manifest.get('status')!r}")

    artifacts = manifest.get("artifacts", {})
    for name in REQUIRED_PREPARED_FILES:
        file_path = root / name
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing prepared artifact: {file_path}")
        if name not in artifacts:
            raise ValueError(f"Artifact {name!r} missing from prep_manifest.json")
        actual_sha = sha256_file(file_path)
        expected_sha = artifacts[name]["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {name}: expected {expected_sha}, got {actual_sha}"
            )

    expected_rows = int(manifest["expected_rows"])
    sample_df = pd.read_parquet(root / "sample.parquet")
    folds_df = pd.read_parquet(root / "fold_assignments.parquet")
    tokens_df = pd.read_parquet(root / "tokenized_inputs.parquet")

    for name, df in (
        ("sample.parquet", sample_df),
        ("fold_assignments.parquet", folds_df),
        ("tokenized_inputs.parquet", tokens_df),
    ):
        if len(df) != expected_rows:
            raise ValueError(f"{name} row count {len(df)} != manifest expected {expected_rows}")

    if not np.array_equal(sample_df["row_id"].to_numpy(), folds_df["row_id"].to_numpy()):
        raise ValueError("row_id alignment mismatch between sample.parquet and fold_assignments")
    if not np.array_equal(sample_df["row_id"].to_numpy(), tokens_df["row_id"].to_numpy()):
        raise ValueError("row_id alignment mismatch between sample.parquet and tokenized_inputs")

    return manifest
