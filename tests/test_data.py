"""Schema validation, strict majority voting, grouping, and real-snapshot checks."""

from __future__ import annotations

from pathlib import Path

import pytest

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.data import (
    EXPECTED_COLUMNS,
    build_paired_sample,
    normalize_group_key,
    read_jsonl,
    strict_majority_vote,
    validate_raw_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_SNAPSHOT = (
    REPO_ROOT
    / "data"
    / "raw"
    / "8af8c0f00b05633c05cc41fbd7650178ababc892_indotoxic2024_annotated_data_v2_final.jsonl"
)


def _make_row(
    text_id: str = "1-1",
    text: str | None = "Halo dunia!",
    annotators: list[str] | None = None,
    tox: list | None = None,
    pol: list | None = None,
    spam: list | None = None,
) -> dict:
    ann = annotators if annotators is not None else ["a1", "a2"]
    row = {col: None for col in EXPECTED_COLUMNS}
    row["text_id"] = text_id
    row["annotators_id"] = ann
    row["text"] = text
    row["initial_paragraph"] = ""
    row["topic"] = "test"
    row["toxicity"] = tox if tox is not None else ["0", "0"]
    row["polarized"] = pol if pol is not None else ["0", "0"]
    row["is_noise_or_spam_text"] = spam if spam is not None else ["0"] * len(ann)
    return row


def test_strict_majority_vote_rules() -> None:
    assert strict_majority_vote(["0"]) == 0
    assert strict_majority_vote(["1"]) == 1
    assert strict_majority_vote(["0", "1"]) is None
    assert strict_majority_vote(["1", "1", "0"]) == 1
    assert strict_majority_vote([0, 0, 1]) == 0
    with pytest.raises(ValueError):
        strict_majority_vote([True, False])
    with pytest.raises(ValueError):
        strict_majority_vote(["2"])
    with pytest.raises(ValueError):
        strict_majority_vote([])


def test_normalize_group_key_preserves_original_intent() -> None:
    assert normalize_group_key("  Halo   \t Dunia!\n") == "halo dunia!"
    assert normalize_group_key("ﬁle  TEST") == "file test"


def test_validate_raw_rows_rejects_bad_structures() -> None:
    cfg = load_config()
    cfg_small = type(cfg)(
        raw={**cfg.raw, "dataset": {**cfg.dataset, "main_rows": 1}},
        source_path=cfg.source_path,
    )
    assert validate_raw_rows([_make_row()], cfg_small).is_valid
    assert not validate_raw_rows([_make_row(tox=["0"])], cfg_small).is_valid
    assert not validate_raw_rows([_make_row(tox=[True, False])], cfg_small).is_valid
    assert not validate_raw_rows([_make_row(text=123)], cfg_small).is_valid  # type: ignore[arg-type]

    missing_col = _make_row()
    del missing_col["topic"]
    assert not validate_raw_rows([missing_col], cfg_small).is_valid


def test_build_paired_sample_excludes_ties_and_missing_text() -> None:
    cfg = load_config()
    rows = [
        _make_row("1-1", "  Halo  dunia! ", ["a1"], ["1"], ["0"], ["0"]),
        _make_row("1-2", "halo dunia!", ["a1", "a2"], ["0", "0"], ["1", "1"], ["1", "1"]),
        _make_row("1-3", "tied tox", ["a1", "a2"], ["0", "1"], ["0", "0"]),
        _make_row("1-4", None, ["a1"], ["0"], ["0"]),
        _make_row("1-5", "   ", ["a1"], ["0"], ["0"]),
        _make_row("1-6", "", ["a1"], ["0"], ["0"]),
    ]
    cfg_small = type(cfg)(
        raw={**cfg.raw, "dataset": {**cfg.dataset, "main_rows": len(rows)}},
        source_path=cfg.source_path,
    )
    sample_df, ledger, examples = build_paired_sample(rows, cfg_small)
    assert len(sample_df) == 2
    assert ledger["unique_group_keys"] == 1
    assert ledger["excluded_tox_tie_only"] == 1
    assert ledger["excluded_missing_text_paired"] == 3
    assert ledger["noise_or_spam_final"] == 1
    assert sample_df.iloc[0]["text"] == "  Halo  dunia! "
    assert examples["valid_example"]["text_id"] == "1-1"
    assert examples["missing_text_example"]["row_id"] == 3


@pytest.mark.skipif(not RAW_SNAPSHOT.is_file(), reason="Local raw snapshot not present")
def test_real_indodiscourse_snapshot_matches_chapter3_counts() -> None:
    cfg = load_config()
    rows = read_jsonl(RAW_SNAPSHOT)
    sample_df, ledger, examples = build_paired_sample(rows, cfg)
    assert ledger["initial_rows"] == 28448
    assert ledger["toxicity_resolved"] == 26609
    assert ledger["toxicity_label_0"] == 24453
    assert ledger["toxicity_label_1"] == 2156
    assert ledger["toxicity_ties"] == 1839
    assert ledger["polarization_resolved"] == 25717
    assert ledger["polarization_label_0"] == 21906
    assert ledger["polarization_label_1"] == 3811
    assert ledger["polarization_ties"] == 2731
    assert ledger["paired_before_missing_text"] == 24856
    assert ledger["excluded_missing_text_paired"] == 1
    assert ledger["final_rows"] == 24855
    assert ledger["unique_group_keys"] == 23040
    assert ledger["single_annotator_rows"] == 15747
    assert ledger["multi_annotator_rows"] == 9108
    assert ledger["noise_or_spam_paired_before_missing"] == 1362
    assert ledger["joint_label_counts"] == {
        "0_0": 20436,
        "0_1": 2591,
        "1_0": 933,
        "1_1": 895,
    }
    assert [m["row_id"] for m in ledger["missing_text_rows"]] == [10295]
    assert examples["valid_example"]["text_id"] == "1-1"
    assert len(sample_df) == 24855
