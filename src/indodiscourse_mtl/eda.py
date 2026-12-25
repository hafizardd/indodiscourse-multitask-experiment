"""Aggregate-only exploratory data analysis and visualization helpers."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import kendalltau

from indodiscourse_mtl.data import ValidationReport, strict_majority_vote
from indodiscourse_mtl.plotting import PALETTE, apply_plot_style
from indodiscourse_mtl.utils import mask_small_count

URL_RE = re.compile(r"(?:https?://|www\.)[^\s]+", re.IGNORECASE)
MENTION_RE = re.compile(r"(?<!\w)@[\w]+")
HASHTAG_RE = re.compile(r"(?<!\w)#[\w]+")
EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")
SUBTYPE_COLUMNS: tuple[str, ...] = (
    "insults",
    "threat_incitement_to_violence",
    "profanity_obscenity",
    "identity_attack",
    "sexually_explicit",
)


def compute_filtering_summary_df(
    validation_report: ValidationReport,
    sample_ledger: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return column-level schema table and Chapter III Table 1 filtering ledger."""
    schema_rows = []
    for item in validation_report.column_stats:
        total = max(validation_report.total_rows, 1)
        schema_rows.append(
            {
                "column": item["column"],
                "non_null_rows": item["non_null_rows"],
                "null_rows": item["null_rows"],
                "null_pct": round(100.0 * item["null_rows"] / total, 2),
                "types": ", ".join(f"{k}:{v}" for k, v in sorted(item["types"].items())),
            }
        )
    schema_df = pd.DataFrame(schema_rows)

    ledger = sample_ledger
    funnel_df = pd.DataFrame(
        [
            {
                "stage": "Dataset awal",
                "rows": ledger["initial_rows"],
                "label_0": None,
                "label_1": None,
            },
            {
                "stage": "Toksisitas terselesaikan",
                "rows": ledger["toxicity_resolved"],
                "label_0": ledger["toxicity_label_0"],
                "label_1": ledger["toxicity_label_1"],
            },
            {
                "stage": "Seri toksisitas",
                "rows": ledger["toxicity_ties"],
                "label_0": None,
                "label_1": None,
            },
            {
                "stage": "Polarisasi terselesaikan",
                "rows": ledger["polarization_resolved"],
                "label_0": ledger["polarization_label_0"],
                "label_1": ledger["polarization_label_1"],
            },
            {
                "stage": "Seri polarisasi",
                "rows": ledger["polarization_ties"],
                "label_0": None,
                "label_1": None,
            },
            {
                "stage": "Berpasangan (sebelum cek teks)",
                "rows": ledger["paired_before_missing_text"],
                "label_0": None,
                "label_1": None,
            },
            {
                "stage": "Sampel berpasangan akhir",
                "rows": ledger["final_rows"],
                "label_0": None,
                "label_1": None,
            },
        ]
    )
    return schema_df, funnel_df


def plot_filtering_funnel(sample_ledger: dict[str, Any]) -> Figure:
    """Visualize row progression from raw snapshot to final 24,855 paired rows."""
    apply_plot_style()
    stages = [
        "Dataset awal",
        "Hapus seri\ntoksisitas saja",
        "Hapus seri\npolarisasi saja",
        "Hapus seri\nkeduanya",
        "Hapus teks\nnull/kosong",
        "Sampel\nakhir",
    ]
    values = [
        sample_ledger["initial_rows"],
        sample_ledger["excluded_tox_tie_only"],
        sample_ledger["excluded_pol_tie_only"],
        sample_ledger["excluded_both_tie"],
        sample_ledger["excluded_missing_text_paired"],
        sample_ledger["final_rows"],
    ]
    colors = [
        PALETTE["navy"],
        PALETTE["vermilion"],
        PALETTE["orange"],
        PALETTE["purple"],
        PALETTE["gray"],
        PALETTE["teal"],
    ]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    bars = ax.bar(stages, values, color=colors, width=0.62, edgecolor="#343A40", linewidth=0.6)
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.015,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Jumlah baris")
    ax.set_title("Alur Penyaringan Data IndoDiscourse (Strict Majority + Teks Tersedia)")
    ax.set_ylim(0, max(values) * 1.15)
    fig.tight_layout()
    return fig


def compute_annotator_and_agreement_stats(rows: list[dict[str, Any]]) -> dict[str, pd.DataFrame]:
    """Summarize annotator count per row, vote ties, and unanimous agreement rates."""
    annot_counter: Counter[int] = Counter()
    records = []
    for row in rows:
        n_ann = len(row["annotators_id"])
        annot_counter[n_ann] += 1
        tox_votes = row["toxicity"]
        pol_votes = row["polarized"]
        tox_maj = strict_majority_vote(tox_votes)
        pol_maj = strict_majority_vote(pol_votes)
        records.append(
            {
                "n_annotators": n_ann,
                "tox_tie": int(tox_maj is None),
                "pol_tie": int(pol_maj is None),
                "tox_unanimous": int(len(set(str(v) for v in tox_votes)) == 1),
                "pol_unanimous": int(len(set(str(v) for v in pol_votes)) == 1),
            }
        )
    df = pd.DataFrame(records)
    by_n = (
        df.groupby("n_annotators", as_index=False)
        .agg(
            rows=("n_annotators", "size"),
            tox_ties=("tox_tie", "sum"),
            pol_ties=("pol_tie", "sum"),
            tox_unanimous_pct=("tox_unanimous", lambda s: round(100.0 * s.mean(), 2)),
            pol_unanimous_pct=("pol_unanimous", lambda s: round(100.0 * s.mean(), 2)),
        )
        .sort_values("n_annotators")
        .reset_index(drop=True)
    )
    by_n["share_pct"] = (100.0 * by_n["rows"] / max(len(rows), 1)).round(2)

    outcome_rows = []
    for col, label in (("tox_tie", "Toksisitas"), ("pol_tie", "Polarisasi")):
        ties = int(df[col].sum())
        resolved = int(len(df) - ties)
        outcome_rows.append(
            {
                "task": label,
                "resolved_rows": resolved,
                "resolved_pct": round(100.0 * resolved / max(len(df), 1), 2),
                "tied_rows": ties,
                "tied_pct": round(100.0 * ties / max(len(df), 1), 2),
            }
        )
    return {"by_annotator_count": by_n, "resolution_summary": pd.DataFrame(outcome_rows)}


def plot_annotator_and_ties(stats: dict[str, pd.DataFrame]) -> Figure:
    """Plot annotator-count distribution and tie vs resolved comparison."""
    apply_plot_style()
    by_n = stats["by_annotator_count"]
    res = stats["resolution_summary"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))
    labels_n = [str(v) for v in by_n["n_annotators"]]
    bars = axes[0].bar(labels_n, by_n["rows"], color=PALETTE["blue"], edgecolor="#343A40", lw=0.6)
    for bar, val, pct in zip(bars, by_n["rows"], by_n["share_pct"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + by_n["rows"].max() * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0].set_xlabel("Jumlah anotator per baris")
    axes[0].set_ylabel("Jumlah baris")
    axes[0].set_title("Distribusi Jumlah Anotator per Baris")
    axes[0].set_ylim(0, by_n["rows"].max() * 1.2)

    x = np.arange(len(res))
    axes[1].bar(x, res["resolved_rows"], width=0.52, color=PALETTE["teal"], label="Terselesaikan")
    axes[1].bar(
        x,
        res["tied_rows"],
        width=0.52,
        bottom=res["resolved_rows"],
        color=PALETTE["vermilion"],
        label="Suara seri",
    )
    for idx, row in res.iterrows():
        axes[1].text(
            idx,
            row["resolved_rows"] / 2,
            f"{int(row['resolved_rows']):,}\n({row['resolved_pct']:.1f}%)",
            ha="center",
            va="center",
            color="white",
            fontsize=8.5,
            fontweight="bold",
        )
        axes[1].text(
            idx,
            row["resolved_rows"] + row["tied_rows"] + len(by_n) * 120,
            f"Seri: {int(row['tied_rows']):,} ({row['tied_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[1].set_xticks(x, res["task"].tolist())
    axes[1].set_ylabel("Jumlah baris (dari 28.448)")
    axes[1].set_title("Hasil Strict Majority Voting per Tugas")
    axes[1].set_ylim(0, (res["resolved_rows"] + res["tied_rows"]).max() * 1.16)
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    return fig


def compute_label_and_cooccurrence_stats(sample_df: pd.DataFrame) -> dict[str, Any]:
    """Compute marginals, 2x2 joint distribution, conditional probs, and Kendall tau-b."""
    n = len(sample_df)
    tox = sample_df["toxicity_label"].to_numpy()
    pol = sample_df["polarized_label"].to_numpy()

    c00 = int(((tox == 0) & (pol == 0)).sum())
    c01 = int(((tox == 0) & (pol == 1)).sum())
    c10 = int(((tox == 1) & (pol == 0)).sum())
    c11 = int(((tox == 1) & (pol == 1)).sum())

    marginals_df = pd.DataFrame(
        [
            {
                "task": "Toksisitas",
                "class_0": int((tox == 0).sum()),
                "class_0_pct": round(100.0 * (tox == 0).mean(), 2),
                "class_1": int((tox == 1).sum()),
                "class_1_pct": round(100.0 * (tox == 1).mean(), 2),
            },
            {
                "task": "Polarisasi",
                "class_0": int((pol == 0).sum()),
                "class_0_pct": round(100.0 * (pol == 0).mean(), 2),
                "class_1": int((pol == 1).sum()),
                "class_1_pct": round(100.0 * (pol == 1).mean(), 2),
            },
        ]
    )

    joint_df = pd.DataFrame(
        [
            {"toxicity": 0, "polarization": 0, "count": c00, "pct": round(100.0 * c00 / n, 2)},
            {"toxicity": 0, "polarization": 1, "count": c01, "pct": round(100.0 * c01 / n, 2)},
            {"toxicity": 1, "polarization": 0, "count": c10, "pct": round(100.0 * c10 / n, 2)},
            {"toxicity": 1, "polarization": 1, "count": c11, "pct": round(100.0 * c11 / n, 2)},
        ]
    )

    tau_res = kendalltau(tox, pol, variant="b")
    tox_pos = c10 + c11
    pol_pos = c01 + c11
    cond_probs = {
        "kendall_tau_b": float(tau_res.statistic),
        "kendall_p_value": float(tau_res.pvalue),
        "p_tox1_given_pol1": float(c11 / pol_pos) if pol_pos > 0 else 0.0,
        "p_pol1_given_tox1": float(c11 / tox_pos) if tox_pos > 0 else 0.0,
    }
    return {
        "marginals": marginals_df,
        "joint": joint_df,
        "matrix": np.array([[c00, c01], [c10, c11]], dtype=np.int64),
        "correlations": cond_probs,
    }


def plot_label_distributions_and_heatmap(stats: dict[str, Any]) -> Figure:
    """Plot class imbalance bars alongside the 2x2 joint label heatmap."""
    apply_plot_style()
    marg = stats["marginals"]
    mat = stats["matrix"]
    total = mat.sum()
    tau = stats["correlations"]["kendall_tau_b"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3))
    x = np.arange(len(marg))
    w = 0.34
    b0 = axes[0].bar(
        x - w / 2, marg["class_0"], w, color=PALETTE["blue"], label="Kelas 0 (Negatif)"
    )
    b1 = axes[0].bar(
        x + w / 2, marg["class_1"], w, color=PALETTE["vermilion"], label="Kelas 1 (Positif)"
    )
    for bars, col_pct in ((b0, "class_0_pct"), (b1, "class_1_pct")):
        for bar, pct in zip(bars, marg[col_pct]):
            val = int(bar.get_height())
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                val + total * 0.015,
                f"{val:,}\n({pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=8.2,
            )
    axes[0].set_xticks(x, marg["task"].tolist())
    axes[0].set_ylabel("Jumlah baris")
    axes[0].set_title("Distribusi Kelas per Tugas (Sampel Akhir)")
    axes[0].set_ylim(0, total * 1.1)
    axes[0].legend(loc="upper right")

    im = axes[1].imshow(mat, cmap="Blues")
    axes[1].grid(False)
    for r in range(2):
        for c in range(2):
            cnt = mat[r, c]
            pct = 100.0 * cnt / max(total, 1)
            txt_color = "white" if cnt > mat.max() * 0.5 else "#212529"
            axes[1].text(
                c,
                r,
                f"{cnt:,}\n({pct:.2f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=10,
            )
    axes[1].set_xticks([0, 1], ["Polarisasi = 0", "Polarisasi = 1"])
    axes[1].set_yticks([0, 1], ["Toksisitas = 0", "Toksisitas = 1"])
    axes[1].set_title(f"Ko-okurensi Label (Kendall τ-b = {tau:.4f})")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def compute_duplicate_spam_topic_subtypes(
    rows: list[dict[str, Any]],
    sample_df: pd.DataFrame,
    mask_threshold: int = 10,
) -> dict[str, Any]:
    """Summarize duplicate clusters, noise/spam, topics, and 5 toxicity subtypes."""
    vc = sample_df["group_key"].value_counts()
    dup_keys = vc[vc > 1].index
    dup_df = sample_df[sample_df["group_key"].isin(dup_keys)]
    conflict_clusters = (
        int((dup_df.groupby("group_key")["joint_label"].nunique() > 1).sum())
        if not dup_df.empty
        else 0
    )

    cluster_sizes_df = pd.DataFrame(
        [
            {"category": "Teks unik (ukuran 1)", "clusters": int((vc == 1).sum())},
            {"category": "Duplikat (ukuran 2)", "clusters": int((vc == 2).sum())},
            {"category": "Duplikat (ukuran 3–5)", "clusters": int(((vc >= 3) & (vc <= 5)).sum())},
            {"category": "Duplikat (ukuran >5)", "clusters": int((vc > 5).sum())},
        ]
    )

    sample_row_ids = set(sample_df["row_id"].astype(int).tolist())
    topic_counter: Counter[str] = Counter()
    subtype_counts: dict[str, dict[str, int]] = {
        col: {"positive": 0, "negative": 0, "tie": 0, "null": 0} for col in SUBTYPE_COLUMNS
    }
    for idx, row in enumerate(rows):
        if idx not in sample_row_ids:
            continue
        topic = row.get("topic")
        topic_label = topic if isinstance(topic, str) and topic.strip() else "NULL/EMPTY"
        topic_counter[topic_label] += 1
        for col in SUBTYPE_COLUMNS:
            val = row.get(col)
            if not isinstance(val, list) or len(val) == 0:
                subtype_counts[col]["null"] += 1
                continue
            maj = strict_majority_vote(val)
            if maj == 1:
                subtype_counts[col]["positive"] += 1
            elif maj == 0:
                subtype_counts[col]["negative"] += 1
            else:
                subtype_counts[col]["tie"] += 1

    top_topics_df = pd.DataFrame(
        [
            {
                "topic": topic,
                "count": cnt,
                "display_count": mask_small_count(cnt, threshold=mask_threshold),
                "pct": round(100.0 * cnt / max(len(sample_df), 1), 2),
            }
            for topic, cnt in topic_counter.most_common(12)
        ]
    )

    subtype_df = (
        pd.DataFrame(
            [
                {
                    "subtype": col,
                    "positive": vals["positive"],
                    "positive_pct": round(100.0 * vals["positive"] / max(len(sample_df), 1), 2),
                    "negative": vals["negative"],
                    "tie": vals["tie"],
                    "null": vals["null"],
                }
                for col, vals in subtype_counts.items()
            ]
        )
        .sort_values("positive", ascending=False)
        .reset_index(drop=True)
    )

    summary = {
        "total_rows": int(len(sample_df)),
        "unique_group_keys": int(len(vc)),
        "exact_unique_texts": int(sample_df["text"].nunique()),
        "duplicate_clusters": int(len(dup_keys)),
        "rows_in_duplicate_clusters": int(len(dup_df)),
        "label_conflict_clusters": conflict_clusters,
        "noise_or_spam_rows": int(sample_df["is_noise_or_spam"].sum()),
        "noise_or_spam_pct": round(100.0 * sample_df["is_noise_or_spam"].mean(), 2),
    }
    return {
        "summary": summary,
        "cluster_sizes": cluster_sizes_df,
        "top_topics": top_topics_df,
        "subtypes": subtype_df,
    }


def plot_clusters_topics_and_subtypes(stats: dict[str, Any]) -> Figure:
    """Plot top topics and prevalence of the five toxicity annotation subtypes."""
    apply_plot_style()
    topics = stats["top_topics"].iloc[::-1]
    subtypes = stats["subtypes"].iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    axes[0].barh(
        topics["topic"], topics["count"], color=PALETTE["blue"], edgecolor="#343A40", lw=0.5
    )
    for y, val in enumerate(topics["count"]):
        axes[0].text(val + topics["count"].max() * 0.015, y, f"{val:,}", va="center", fontsize=8)
    axes[0].set_xlabel("Jumlah baris (sampel akhir)")
    axes[0].set_title("12 Topik Terbanyak pada Sampel Akhir")
    axes[0].set_xlim(0, topics["count"].max() * 1.18)

    pretty_names = [s.replace("_", " ") for s in subtypes["subtype"]]
    axes[1].barh(
        pretty_names, subtypes["positive"], color=PALETTE["vermilion"], edgecolor="#343A40", lw=0.5
    )
    for y, val, pct in zip(range(len(subtypes)), subtypes["positive"], subtypes["positive_pct"]):
        axes[1].text(
            val + subtypes["positive"].max() * 0.015,
            y,
            f"{val:,} ({pct:.2f}%)",
            va="center",
            fontsize=8,
        )
    axes[1].set_xlabel("Jumlah baris positif (strict majority)")
    axes[1].set_title("Prevalensi Lima Subjenis Toksisitas (Audit Saja)")
    axes[1].set_xlim(0, subtypes["positive"].max() * 1.28)
    fig.tight_layout()
    return fig


def compute_text_markers_and_lengths(sample_df: pd.DataFrame) -> dict[str, Any]:
    """Compute surface text markers (preserved untouched) and char/word lengths."""
    texts = sample_df["text"].tolist()
    n = max(len(texts), 1)
    marker_counts: Counter[str] = Counter()
    char_lens = np.empty(len(texts), dtype=np.int32)
    word_lens = np.empty(len(texts), dtype=np.int32)

    for i, text in enumerate(texts):
        char_lens[i] = len(text)
        word_lens[i] = len(text.split())
        if EMOJI_RE.search(text):
            marker_counts["emoji_like"] += 1
        if URL_RE.search(text):
            marker_counts["url"] += 1
        if MENTION_RE.search(text):
            marker_counts["mention"] += 1
        if HASHTAG_RE.search(text):
            marker_counts["hashtag"] += 1
        if any(ord(ch) > 127 for ch in text):
            marker_counts["non_ascii"] += 1
        has_upper = any(ch.isupper() for ch in text if ch.isalpha())
        has_lower = any(ch.islower() for ch in text if ch.isalpha())
        if has_upper and has_lower:
            marker_counts["mixed_case"] += 1
        if unicodedata.normalize("NFKC", text) != text:
            marker_counts["nfkc_would_change"] += 1

    markers_df = (
        pd.DataFrame(
            [
                {
                    "marker": k,
                    "count": marker_counts[k],
                    "pct": round(100.0 * marker_counts[k] / n, 2),
                }
                for k in (
                    "mixed_case",
                    "mention",
                    "url",
                    "hashtag",
                    "non_ascii",
                    "emoji_like",
                    "nfkc_would_change",
                )
            ]
        )
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )

    pcts = [50, 75, 90, 95, 99, 100]
    lengths_df = pd.DataFrame(
        [
            {
                "unit": "karakter",
                "mean": round(float(char_lens.mean()), 2),
                **{f"p{p}": int(np.percentile(char_lens, p)) for p in pcts},
            },
            {
                "unit": "kata (spasi)",
                "mean": round(float(word_lens.mean()), 2),
                **{f"p{p}": int(np.percentile(word_lens, p)) for p in pcts},
            },
        ]
    )
    return {
        "markers": markers_df,
        "lengths": lengths_df,
        "char_lens": char_lens,
        "word_lens": word_lens,
    }


def plot_text_markers_and_lengths(stats: dict[str, Any]) -> Figure:
    """Plot preserved surface marker prevalence and word-length histogram."""
    apply_plot_style()
    markers = stats["markers"].iloc[::-1]
    word_lens = stats["word_lens"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    axes[0].barh(
        markers["marker"], markers["pct"], color=PALETTE["teal"], edgecolor="#343A40", lw=0.5
    )
    for y, pct, cnt in zip(range(len(markers)), markers["pct"], markers["count"]):
        axes[0].text(pct + 1.2, y, f"{pct:.1f}% ({cnt:,})", va="center", fontsize=8.2)
    axes[0].set_xlabel("Persentase baris (%)")
    axes[0].set_title("Penanda Teks yang Dipertahankan Tanpa Pembersihan")
    axes[0].set_xlim(0, max(markers["pct"].max() * 1.32, 10))

    clipped = np.clip(word_lens, 0, 200)
    axes[1].hist(clipped, bins=40, color=PALETTE["sky"], edgecolor="#343A40", linewidth=0.4)
    p95 = float(np.percentile(word_lens, 95))
    axes[1].axvline(
        p95, color=PALETTE["vermilion"], linestyle="--", linewidth=1.4, label=f"P95 = {p95:.0f}"
    )
    axes[1].set_xlabel("Jumlah kata (dipotong tampilan pada 200)")
    axes[1].set_ylabel("Jumlah baris")
    axes[1].set_title("Distribusi Panjang Teks (Satuan Kata)")
    axes[1].legend()
    fig.tight_layout()
    return fig


def compute_tokenizer_length_audit(
    sample_df: pd.DataFrame,
    tokenizer: Any,
    max_length: int = 512,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Measure untruncated subword lengths and truncation rates by label quadrant."""
    texts = sample_df["text"].tolist()
    lengths: list[int] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        enc = tokenizer(
            chunk,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        lengths.extend(len(ids) for ids in enc["input_ids"])

    arr = np.asarray(lengths, dtype=np.int32)
    trunc_mask = arr > max_length
    pcts = [50, 75, 90, 95, 99, 100]
    summary = {
        "max_length_limit": int(max_length),
        "total_rows": int(len(arr)),
        "truncated_rows": int(trunc_mask.sum()),
        "truncated_pct": round(100.0 * trunc_mask.mean(), 2),
        "within_limit_pct": round(100.0 * (~trunc_mask).mean(), 2),
        "mean_tokens": round(float(arr.mean()), 2),
        "percentiles": {f"p{p}": int(np.percentile(arr, p)) for p in pcts},
    }

    tmp = sample_df[["toxicity_label", "polarized_label"]].copy()
    tmp["token_len"] = arr
    tmp["truncated"] = trunc_mask.astype(int)
    by_quad = tmp.groupby(["toxicity_label", "polarized_label"], as_index=False).agg(
        rows=("token_len", "size"),
        mean_tokens=("token_len", "mean"),
        truncated_rows=("truncated", "sum"),
        truncated_pct=("truncated", lambda s: round(100.0 * s.mean(), 2)),
    )
    by_quad["mean_tokens"] = by_quad["mean_tokens"].round(2)
    return {"summary": summary, "by_quadrant": by_quad, "token_lengths": arr}


def plot_token_length_distribution(audit: dict[str, Any]) -> Figure:
    """Plot IndoBERTweet token-length histogram with the 512-token truncation line."""
    apply_plot_style()
    arr = audit["token_lengths"]
    limit = audit["summary"]["max_length_limit"]
    trunc = audit["summary"]["truncated_rows"]
    pct_in = audit["summary"]["within_limit_pct"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    clipped = np.clip(arr, 0, limit + 250)
    axes[0].hist(clipped, bins=45, color=PALETTE["navy"], edgecolor="white", linewidth=0.4)
    axes[0].axvline(
        limit,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.6,
        label=f"Batas {limit} (terpotong: {trunc:,})",
    )
    axes[0].set_xlabel("Panjang token (dengan [CLS]/[SEP], klip visual di 762)")
    axes[0].set_ylabel("Jumlah baris")
    axes[0].set_title(f"Distribusi Panjang Token ({pct_in:.2f}% ≤ {limit})")
    axes[0].legend()

    by_quad = audit["by_quadrant"]
    labels = [f"({int(r.toxicity_label)},{int(r.polarized_label)})" for r in by_quad.itertuples()]
    bars = axes[1].bar(
        labels, by_quad["truncated_pct"], color=PALETTE["orange"], edgecolor="#343A40", lw=0.6
    )
    for bar, val, cnt in zip(bars, by_quad["truncated_pct"], by_quad["truncated_rows"]):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + max(by_quad["truncated_pct"].max() * 0.04, 0.08),
            f"{val:.2f}%\n({int(cnt)})",
            ha="center",
            va="bottom",
            fontsize=8.3,
        )
    axes[1].set_xlabel("Kuadran label (Toksisitas, Polarisasi)")
    axes[1].set_ylabel("Persentase terpotong (%)")
    axes[1].set_title("Rasio Pemotongan (>512 Token) per Kuadran Label")
    axes[1].set_ylim(0, max(by_quad["truncated_pct"].max() * 1.32, 1.0))
    fig.tight_layout()
    return fig
