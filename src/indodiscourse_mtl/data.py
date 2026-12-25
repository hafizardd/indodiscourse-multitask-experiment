"""Dataset download, schema validation, strict majority voting, and sample construction."""

from __future__ import annotations

import json
import re
import unicodedata
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from indodiscourse_mtl.config import ExperimentConfig
from indodiscourse_mtl.utils import sha256_file

EXPECTED_COLUMNS: tuple[str, ...] = (
    "text_id",
    "annotators_id",
    "text",
    "initial_paragraph",
    "topic",
    "is_noise_or_spam_text",
    "related_to_election_2024",
    "toxicity",
    "polarized",
    "profanity_obscenity",
    "threat_incitement_to_violence",
    "insults",
    "identity_attack",
    "sexually_explicit",
)
CORE_VOTE_COLUMNS: tuple[str, ...] = ("toxicity", "polarized")
AUX_LIST_COLUMNS: tuple[str, ...] = (
    "is_noise_or_spam_text",
    "related_to_election_2024",
    "profanity_obscenity",
    "threat_incitement_to_violence",
    "insults",
    "identity_attack",
    "sexually_explicit",
)
NULLABLE_STRING_COLUMNS: tuple[str, ...] = ("text", "initial_paragraph", "topic")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class ValidationReport:
    """Structured audit report from strict JSONL schema validation."""

    total_rows: int
    expected_rows: int
    column_stats: list[dict[str, Any]]
    anomalies: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "expected_rows": self.expected_rows,
            "is_valid": self.is_valid,
            "anomaly_count": len(self.anomalies),
            "warning_count": len(self.warnings),
            "anomalies": self.anomalies,
            "warnings": self.warnings,
            "column_stats": self.column_stats,
        }


def download_or_locate_raw_jsonl(
    cfg: ExperimentConfig,
    cache_dir: str | Path = "/tmp",
    local_raw_dir: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Locate a verified local raw JSONL snapshot or download the pinned HF file to cache."""
    ds = cfg.dataset
    repo_id = ds["repo_id"]
    revision = ds["revision"]
    filename = ds["filename"]
    expected_sha = ds["sha256"].lower()
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{filename}"

    candidates: list[Path] = []
    if local_raw_dir is not None:
        raw_root = Path(local_raw_dir)
        candidates.extend([raw_root / f"{revision}_{filename}", raw_root / filename])
    else:
        default_local = Path("data") / "raw"
        candidates.extend([default_local / f"{revision}_{filename}", default_local / filename])

    for candidate in candidates:
        if candidate.is_file():
            actual_sha = sha256_file(candidate)
            if actual_sha == expected_sha:
                return candidate.resolve(), {
                    "source": "local_verified",
                    "path": str(candidate.resolve()),
                    "url": url,
                    "repo_id": repo_id,
                    "revision": revision,
                    "filename": filename,
                    "sha256": actual_sha,
                    "size_bytes": candidate.stat().st_size,
                }
            raise ValueError(
                f"Local snapshot SHA-256 mismatch for {candidate}: "
                f"expected {expected_sha}, got {actual_sha}"
            )

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    target = cache_path / f"{revision}_{filename}"
    if target.is_file():
        actual_sha = sha256_file(target)
        if actual_sha == expected_sha:
            return target.resolve(), {
                "source": "cache_verified",
                "path": str(target.resolve()),
                "url": url,
                "repo_id": repo_id,
                "revision": revision,
                "filename": filename,
                "sha256": actual_sha,
                "size_bytes": target.stat().st_size,
            }
        target.unlink()

    tmp_target = target.with_suffix(target.suffix + ".part")
    urllib.request.urlretrieve(url, tmp_target)
    actual_sha = sha256_file(tmp_target)
    if actual_sha != expected_sha:
        tmp_target.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded snapshot SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
        )
    tmp_target.replace(target)
    return target.resolve(), {
        "source": "huggingface_download",
        "path": str(target.resolve()),
        "url": url,
        "repo_id": repo_id,
        "revision": revision,
        "filename": filename,
        "sha256": actual_sha,
        "size_bytes": target.stat().st_size,
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSON Lines file into a list of dicts."""
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no} is not a JSON object")
            rows.append(obj)
    return rows


def _parse_binary_vote(value: Any) -> int:
    """Parse ``'0'``/``'1'`` or ``0``/``1`` while explicitly rejecting booleans."""
    if isinstance(value, bool):
        raise ValueError(f"Boolean vote is not allowed: {value!r}")
    if value in (0, "0"):
        return 0
    if value in (1, "1"):
        return 1
    raise ValueError(f"Invalid binary vote value: {value!r}")


def strict_majority_vote(votes: list[Any]) -> int | None:
    """Compute Chapter III Eq. (1) strict-majority binary label; returns None on tie."""
    if not isinstance(votes, list) or len(votes) == 0:
        raise ValueError(f"votes must be a non-empty list, got {votes!r}")
    parsed = [_parse_binary_vote(v) for v in votes]
    total = len(parsed)
    ones = sum(parsed)
    zeros = total - ones
    if ones > total / 2:
        return 1
    if zeros > total / 2:
        return 0
    return None


def normalize_group_key(text: str) -> str:
    """Build grouping key via NFKC, casefold, trim, and collapsed whitespace."""
    normalized = unicodedata.normalize("NFKC", text).casefold().strip()
    return _WHITESPACE_RE.sub(" ", normalized)


def is_missing_text(text: Any) -> bool:
    """Return True when ``text`` is None, empty, or whitespace-only."""
    return text is None or (isinstance(text, str) and text.strip() == "")


def validate_raw_rows(rows: list[dict[str, Any]], cfg: ExperimentConfig) -> ValidationReport:
    """Validate raw IndoDiscourse JSONL rows strictly against Chapter III schema rules."""
    expected_rows = int(cfg.dataset["main_rows"])
    expected_cols = tuple(cfg.schema.keys())
    anomalies: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    null_counts: dict[str, int] = {col: 0 for col in expected_cols}
    missing_key_counts: dict[str, int] = {col: 0 for col in expected_cols}
    type_counts: dict[str, dict[str, int]] = {col: {} for col in expected_cols}

    for idx, row in enumerate(rows):
        for col in expected_cols:
            if col not in row:
                missing_key_counts[col] += 1
                anomalies.append({"row_index": idx, "column": col, "reason": "missing_column"})
                continue
            val = row[col]
            tname = type(val).__name__
            type_counts[col][tname] = type_counts[col].get(tname, 0) + 1
            if val is None:
                null_counts[col] += 1

        if "text_id" in row and (not isinstance(row["text_id"], str) or row["text_id"] == ""):
            anomalies.append({"row_index": idx, "column": "text_id", "reason": "invalid_text_id"})

        annotators = row.get("annotators_id")
        if not isinstance(annotators, list) or len(annotators) == 0:
            anomalies.append(
                {"row_index": idx, "column": "annotators_id", "reason": "empty_or_non_list"}
            )
            n_annot = None
        else:
            n_annot = len(annotators)
            if any(not isinstance(a, str) or a == "" for a in annotators):
                anomalies.append(
                    {"row_index": idx, "column": "annotators_id", "reason": "invalid_annotator_id"}
                )

        if "text" in row and row["text"] is not None and not isinstance(row["text"], str):
            anomalies.append(
                {"row_index": idx, "column": "text", "reason": "non_string_non_null_text"}
            )
        elif "text" in row and is_missing_text(row["text"]):
            warnings.append(
                {"row_index": idx, "column": "text", "reason": "missing_text_excluded_later"}
            )

        for col in ("initial_paragraph", "topic"):
            if col in row and row[col] is not None and not isinstance(row[col], str):
                anomalies.append({"row_index": idx, "column": col, "reason": "non_string_non_null"})

        for col in CORE_VOTE_COLUMNS:
            votes = row.get(col)
            if not isinstance(votes, list):
                anomalies.append({"row_index": idx, "column": col, "reason": "non_list_votes"})
                continue
            if n_annot is not None and len(votes) != n_annot:
                anomalies.append(
                    {"row_index": idx, "column": col, "reason": "vote_length_mismatch"}
                )
            for v in votes:
                try:
                    _parse_binary_vote(v)
                except ValueError:
                    anomalies.append({"row_index": idx, "column": col, "reason": "non_binary_vote"})
                    break

        for col in AUX_LIST_COLUMNS:
            if col not in row or row[col] is None:
                continue
            votes = row[col]
            if not isinstance(votes, list):
                anomalies.append({"row_index": idx, "column": col, "reason": "non_list_aux"})
                continue
            if n_annot is not None and len(votes) != n_annot:
                warnings.append({"row_index": idx, "column": col, "reason": "aux_length_mismatch"})

    if len(rows) != expected_rows:
        anomalies.append(
            {
                "row_index": -1,
                "column": "__table__",
                "reason": f"row_count_mismatch_{len(rows)}_vs_{expected_rows}",
            }
        )

    column_stats = []
    for col in expected_cols:
        column_stats.append(
            {
                "column": col,
                "non_null_rows": len(rows) - null_counts[col] - missing_key_counts[col],
                "null_rows": null_counts[col],
                "missing_key_rows": missing_key_counts[col],
                "types": type_counts[col],
            }
        )

    return ValidationReport(
        total_rows=len(rows),
        expected_rows=expected_rows,
        column_stats=column_stats,
        anomalies=anomalies,
        warnings=warnings,
        is_valid=len(anomalies) == 0,
    )


def _optional_majority_flag(votes: Any) -> int:
    if not isinstance(votes, list) or len(votes) == 0:
        return 0
    try:
        result = strict_majority_vote(votes)
    except ValueError:
        return 0
    return 1 if result == 1 else 0


def build_paired_sample(
    rows: list[dict[str, Any]],
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Apply Chapter III sample selection and strict-majority aggregation.

    Returns ``(sample_df, sample_ledger, row_examples)``.
    """
    validation = validate_raw_rows(rows, cfg)
    if not validation.is_valid:
        preview = validation.anomalies[:5]
        raise ValueError(f"Raw dataset failed strict schema validation: {preview}")

    tox_0 = tox_1 = tox_tie = 0
    pol_0 = pol_1 = pol_tie = 0
    paired_before_missing = 0
    spam_paired_before_missing = 0
    spam_final = 0

    excl_tox_tie_only = 0
    excl_pol_tie_only = 0
    excl_both_tie = 0
    excl_missing_text_paired = 0
    missing_text_rows: list[dict[str, Any]] = []

    records: list[dict[str, Any]] = []
    tied_example: dict[str, Any] | None = None
    missing_example: dict[str, Any] | None = None
    valid_example: dict[str, Any] | None = None

    for idx, row in enumerate(rows):
        tox = strict_majority_vote(row["toxicity"])
        pol = strict_majority_vote(row["polarized"])
        text = row["text"]
        spam_flag = _optional_majority_flag(row.get("is_noise_or_spam_text"))

        if tox == 0:
            tox_0 += 1
        elif tox == 1:
            tox_1 += 1
        else:
            tox_tie += 1

        if pol == 0:
            pol_0 += 1
        elif pol == 1:
            pol_1 += 1
        else:
            pol_tie += 1

        missing = is_missing_text(text)
        if missing:
            missing_entry = {
                "row_id": idx,
                "text_id": row["text_id"],
                "text_repr": repr(text),
                "toxicity_votes": row["toxicity"],
                "polarized_votes": row["polarized"],
                "toxicity_label": tox,
                "polarized_label": pol,
            }
            missing_text_rows.append(missing_entry)
            if missing_example is None:
                missing_example = missing_entry

        if tox is None and pol is None:
            excl_both_tie += 1
        elif tox is None:
            excl_tox_tie_only += 1
        elif pol is None:
            excl_pol_tie_only += 1

        if (tox is None or pol is None) and tied_example is None:
            tied_example = {
                "row_id": idx,
                "text_id": row["text_id"],
                "text_preview": (text[:120] if isinstance(text, str) else repr(text)),
                "toxicity_votes": row["toxicity"],
                "polarized_votes": row["polarized"],
                "toxicity_label": tox,
                "polarized_label": pol,
            }

        if tox is not None and pol is not None:
            paired_before_missing += 1
            if spam_flag == 1:
                spam_paired_before_missing += 1
            if missing:
                excl_missing_text_paired += 1
                continue
            if spam_flag == 1:
                spam_final += 1
            gkey = normalize_group_key(text)
            record = {
                "row_id": idx,
                "text_id": row["text_id"],
                "text": text,
                "toxicity_label": int(tox),
                "polarized_label": int(pol),
                "joint_label": int(tox * 2 + pol),
                "group_key": gkey,
                "n_annotators": len(row["annotators_id"]),
                "is_noise_or_spam": int(spam_flag),
            }
            records.append(record)
            if row["text_id"] == "1-1":
                valid_example = {
                    **record,
                    "toxicity_votes": row["toxicity"],
                    "polarized_votes": row["polarized"],
                }

    sample_df = pd.DataFrame(records)
    if not sample_df.empty:
        sample_df = sample_df.sort_values("row_id").reset_index(drop=True)
        if valid_example is None:
            first = sample_df.iloc[0]
            idx0 = int(first["row_id"])
            valid_example = {
                **first.to_dict(),
                "toxicity_votes": rows[idx0]["toxicity"],
                "polarized_votes": rows[idx0]["polarized"],
            }

    dup_example: dict[str, Any] | None = None
    if not sample_df.empty:
        vc = sample_df["group_key"].value_counts()
        dup_keys = vc[vc > 1].index.tolist()
        if dup_keys:
            # Prefer a cluster showing case/whitespace normalization if available.
            chosen_key = dup_keys[0]
            for key in dup_keys[:50]:
                subset = sample_df[sample_df["group_key"] == key]
                if subset["text"].nunique() > 1:
                    chosen_key = key
                    break
            dup_subset = sample_df[sample_df["group_key"] == chosen_key]
            dup_example = {
                "group_key": chosen_key,
                "cluster_size": int(len(dup_subset)),
                "distinct_raw_texts": int(dup_subset["text"].nunique()),
                "distinct_label_pairs": int(dup_subset["joint_label"].nunique()),
                "rows": dup_subset[
                    ["row_id", "text_id", "text", "toxicity_label", "polarized_label"]
                ]
                .head(5)
                .to_dict(orient="records"),
            }

    joint_counts = {
        "0_0": int(((sample_df["toxicity_label"] == 0) & (sample_df["polarized_label"] == 0)).sum())
        if not sample_df.empty
        else 0,
        "0_1": int(((sample_df["toxicity_label"] == 0) & (sample_df["polarized_label"] == 1)).sum())
        if not sample_df.empty
        else 0,
        "1_0": int(((sample_df["toxicity_label"] == 1) & (sample_df["polarized_label"] == 0)).sum())
        if not sample_df.empty
        else 0,
        "1_1": int(((sample_df["toxicity_label"] == 1) & (sample_df["polarized_label"] == 1)).sum())
        if not sample_df.empty
        else 0,
    }

    sample_ledger = {
        "initial_rows": len(rows),
        "toxicity_resolved": tox_0 + tox_1,
        "toxicity_label_0": tox_0,
        "toxicity_label_1": tox_1,
        "toxicity_ties": tox_tie,
        "polarization_resolved": pol_0 + pol_1,
        "polarization_label_0": pol_0,
        "polarization_label_1": pol_1,
        "polarization_ties": pol_tie,
        "paired_before_missing_text": paired_before_missing,
        "excluded_tox_tie_only": excl_tox_tie_only,
        "excluded_pol_tie_only": excl_pol_tie_only,
        "excluded_both_tie": excl_both_tie,
        "excluded_missing_text_paired": excl_missing_text_paired,
        "missing_text_rows": missing_text_rows,
        "final_rows": int(len(sample_df)),
        "unique_group_keys": int(sample_df["group_key"].nunique()) if not sample_df.empty else 0,
        "single_annotator_rows": int((sample_df["n_annotators"] == 1).sum())
        if not sample_df.empty
        else 0,
        "multi_annotator_rows": int((sample_df["n_annotators"] > 1).sum())
        if not sample_df.empty
        else 0,
        "noise_or_spam_paired_before_missing": spam_paired_before_missing,
        "noise_or_spam_final": spam_final,
        "joint_label_counts": joint_counts,
        "final_toxicity_positive": joint_counts["1_0"] + joint_counts["1_1"],
        "final_polarization_positive": joint_counts["0_1"] + joint_counts["1_1"],
    }

    row_examples = {
        "valid_example": valid_example,
        "tied_example": tied_example,
        "missing_text_example": missing_example,
        "duplicate_cluster_example": dup_example,
    }
    return sample_df, sample_ledger, row_examples
