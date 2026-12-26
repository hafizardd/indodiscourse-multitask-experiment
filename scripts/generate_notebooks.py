"""Generate all 9 reproducible Kaggle notebooks and kernel-metadata.json files.

Run with ``--check`` to verify checked-in notebooks match the generator output byte-for-byte.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
KAGGLE_USER = "lituldust"
REPO_URL = "https://github.com/hafizardd/indodiscourse-multitask-experiment.git"
DEFAULT_REPO_REF = "main"

BOOTSTRAP_CODE = f'''import importlib.util
import subprocess
import sys
from pathlib import Path

REPO_URL = "{REPO_URL}"
REPO_REF = "{DEFAULT_REPO_REF}"  # Ubah ke branch atau commit SHA tertentu jika diperlukan

local_candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parents[1]]
repo_root = next(
    (p for p in local_candidates if (p / "src" / "indodiscourse_mtl").is_dir()),
    None,
)

if repo_root is None:
    repo_root = Path("/tmp/indodiscourse-repo")
    if not repo_root.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "--branch", REPO_REF, REPO_URL, str(repo_root)]
        )
    else:
        subprocess.check_call(
            ["git", "-C", str(repo_root), "fetch", "--depth", "1", "origin", REPO_REF]
        )
        subprocess.check_call(["git", "-C", str(repo_root), "checkout", "--force", "FETCH_HEAD"])

src_path = str((repo_root / "src").resolve())
if src_path not in sys.path:
    sys.path.insert(0, src_path)

required_pkgs = {{
    "pyarrow": "pyarrow",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "tqdm": "tqdm",
    "transformers": "transformers",
}}
missing = [pkg for mod, pkg in required_pkgs.items() if importlib.util.find_spec(mod) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

git_sha = None
if (repo_root / ".git").exists():
    git_sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()

print(f"repo_root={{repo_root}}")
print(f"git_sha={{git_sha}}")
'''


def _make_nb(slug: str, cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    nb_cells = []
    for idx, (ctype, source) in enumerate(cells):
        clean = source.strip("\n") + "\n"
        cell_id = f"{slug}-c{idx:02d}"
        if ctype == "md":
            nb_cells.append(new_markdown_cell(clean, id=cell_id))
        elif ctype == "code":
            nb_cells.append(new_code_cell(clean, id=cell_id))
        else:
            raise ValueError(f"Unknown cell type: {ctype}")
    nb = new_notebook(cells=nb_cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nb.nbformat = 4
    nb.nbformat_minor = 5
    return nb


def _kernel_meta(
    slug: str,
    title: str,
    code_file: str,
    *,
    enable_gpu: bool,
    kernel_sources: list[str],
) -> dict[str, Any]:
    return {
        "id": f"{KAGGLE_USER}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_internet": "true",
        "machine_shape": "",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": kernel_sources,
        "model_sources": [],
    }


def _build_eda_notebook() -> nbformat.NotebookNode:
    return _make_nb(
        "nb01-eda",
        [
            (
                "md",
                """# 01 — Analisis Data Eksploratif (EDA) IndoDiscourse

Notebook ini menjalankan audit eksploratif terperinci terhadap *snapshot* kanonis `Exqrch/IndoDiscourse` (konfigurasi `main`, revisi tersemat) sesuai Bab III proposal revisi 23 Desember 2026.

Setiap tahapan menampilkan **tabel hasil cetak** dan **visualisasi** secara langsung. Seluruh berkas keluaran di `/kaggle/working/eda/` hanya memuat ringkasan agregat (hitungan kecil `0 < n < 10` disamarkan) tanpa menyimpan teks mentah atau identitas anotator.

- **Prasyarat:** tidak ada (independen, berjalan di CPU dengan internet aktif).
- **Keluaran:** laporan JSON, tabel CSV agregat, dan 6 gambar PNG.
""",
            ),
            ("md", "## 0. Bootstrap Repositori dan Konfigurasi"),
            ("code", BOOTSTRAP_CODE),
            (
                "code",
                """import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.data import (
    build_paired_sample,
    download_or_locate_raw_jsonl,
    read_jsonl,
    validate_raw_rows,
)
from indodiscourse_mtl.eda import (
    compute_annotator_and_agreement_stats,
    compute_duplicate_spam_topic_subtypes,
    compute_filtering_summary_df,
    compute_label_and_cooccurrence_stats,
    compute_text_markers_and_lengths,
    compute_tokenizer_length_audit,
    plot_annotator_and_ties,
    plot_clusters_topics_and_subtypes,
    plot_filtering_funnel,
    plot_label_distributions_and_heatmap,
    plot_text_markers_and_lengths,
    plot_token_length_distribution,
)
from indodiscourse_mtl.plotting import save_figure
from indodiscourse_mtl.tokenization import load_pinned_tokenizer
from indodiscourse_mtl.utils import collect_runtime_environment, sha256_file, write_json_atomic

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)

cfg = load_config(repo_root / "config" / "experiment.toml")
work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else (repo_root / "outputs")
out_dir = work_root / "eda"
out_dir.mkdir(parents=True, exist_ok=True)
fig_dir = out_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

runtime_env = collect_runtime_environment(repo_root=repo_root)
print("=== LINGKUNGAN EKSEKUSI ===")
print(json.dumps(runtime_env, indent=2))
print(f"Dataset tersemat: {cfg.dataset['repo_id']} @ {cfg.dataset['revision']}")
print(f"Model/tokenizer : {cfg.model['repo_id']} @ {cfg.model['revision']}")
print(f"Direktori output: {out_dir}")
""",
            ),
            ("md", "## 1. Unduh Snapshot Kanonis dan Verifikasi SHA-256"),
            (
                "code",
                """raw_path, provenance = download_or_locate_raw_jsonl(
    cfg,
    cache_dir=cfg.sample["raw_cache_dir"],
    local_raw_dir=repo_root / "data" / "raw",
)
raw_rows = read_jsonl(raw_path)
print("=== PROVENANCE SUMBER DATA ===")
print(json.dumps(provenance, indent=2))
print(f"Jumlah baris JSONL terbaca: {len(raw_rows):,}")
""",
            ),
            ("md", "## 2. Audit Skema 14 Kolom dan Alur Penyaringan Bab III"),
            (
                "code",
                """validation = validate_raw_rows(raw_rows, cfg)
sample_df, sample_ledger, row_examples = build_paired_sample(raw_rows, cfg)
schema_df, funnel_df = compute_filtering_summary_df(validation, sample_ledger)

print(f"Status validasi skema: valid={validation.is_valid}")
print(f"Anomali struktural   : {len(validation.anomalies)}")
print(f"Peringatan data      : {len(validation.warnings)}")
if validation.warnings:
    print("Detail peringatan (5 pertama):")
    display(pd.DataFrame(validation.warnings[:5]))

print("\\n=== TABEL SKEMA 14 KOLOM ===")
display(schema_df)
schema_df.to_csv(out_dir / "schema_audit.csv", index=False)

print("\\n=== TABEL PENYARINGAN (BAB III TABEL 1) ===")
display(funnel_df)
funnel_df.to_csv(out_dir / "filtering_ledger.csv", index=False)

print("\\nRingkasan pengecualian saling lepas:")
print(f"  - Seri toksisitas saja       : {sample_ledger['excluded_tox_tie_only']:,}")
print(f"  - Seri polarisasi saja       : {sample_ledger['excluded_pol_tie_only']:,}")
print(f"  - Seri kedua tugas sekaligus : {sample_ledger['excluded_both_tie']:,}")
print(f"  - Teks null/kosong berpasang : {sample_ledger['excluded_missing_text_paired']:,}")
print(f"  - Sampel akhir               : {sample_ledger['final_rows']:,}")
print(f"  - Noise/spam dipertahankan   : {sample_ledger['noise_or_spam_final']:,}")

fig1 = plot_filtering_funnel(sample_ledger)
save_figure(fig1, fig_dir / "01_filtering_funnel.png")
plt.show()
""",
            ),
            ("md", "## 3. Jumlah Anotator, Kesepakatan Bulat, dan Suara Seri"),
            (
                "code",
                """annot_stats = compute_annotator_and_agreement_stats(raw_rows)
print("=== DISTRIBUSI JUMLAH ANOTATOR PER BARIS ===")
display(annot_stats["by_annotator_count"])
annot_stats["by_annotator_count"].to_csv(out_dir / "annotator_counts.csv", index=False)

print("\\n=== RINGKASAN SUARA TERSESELESAIKAN VS SERI ===")
display(annot_stats["resolution_summary"])
annot_stats["resolution_summary"].to_csv(out_dir / "vote_resolution.csv", index=False)

fig2 = plot_annotator_and_ties(annot_stats)
save_figure(fig2, fig_dir / "02_annotator_and_ties.png")
plt.show()
""",
            ),
            ("md", "## 4. Distribusi Kelas, Ko-okurensi 2×2, dan Korelasi Kendall τ-b"),
            (
                "code",
                """label_stats = compute_label_and_cooccurrence_stats(sample_df)
print("=== DISTRIBUSI MARGINAL PER TUGAS (SAMPEL AKHIR) ===")
display(label_stats["marginals"])
label_stats["marginals"].to_csv(out_dir / "label_marginals.csv", index=False)

print("\\n=== DISTRIBUSI PASANGAN LABEL GABUNGAN (BAB III TABEL 3) ===")
display(label_stats["joint"])
label_stats["joint"].to_csv(out_dir / "label_joint.csv", index=False)

corr = label_stats["correlations"]
print("\\n=== KORELASI DAN PELUANG BERSYARAT ===")
print(f"Kendall tau-b           : {corr['kendall_tau_b']:.4f} (p = {corr['kendall_p_value']:.3e})")
print(f"P(tox=1 | pol=1)        : {corr['p_tox1_given_pol1']:.4f}")
print(f"P(pol=1 | tox=1)        : {corr['p_pol1_given_tox1']:.4f}")

fig3 = plot_label_distributions_and_heatmap(label_stats)
save_figure(fig3, fig_dir / "03_label_distribution_heatmap.png")
plt.show()
""",
            ),
            ("md", "## 5. Klaster Duplikat, Noise/Spam, Topik, dan Lima Subjenis Toksisitas"),
            (
                "code",
                """meta_stats = compute_duplicate_spam_topic_subtypes(
    raw_rows,
    sample_df,
    mask_threshold=int(cfg.sample["mask_aggregate_counts_below"]),
)
print("=== RINGKASAN DUPLIKAT & NOISE/SPAM ===")
print(json.dumps(meta_stats["summary"], indent=2))
print("\\n=== KATEGORI UKURAN KLASTER group_key ===")
display(meta_stats["cluster_sizes"])
print("\\n=== 12 TOPIK TERBANYAK (SAMPEL AKHIR) ===")
display(meta_stats["top_topics"])
print("\\n=== PREVALENSI 5 SUBJENIS TOKSISITAS (AUDIT SAJA, TIDAK JADI FITUR) ===")
display(meta_stats["subtypes"])

meta_stats["cluster_sizes"].to_csv(out_dir / "cluster_sizes.csv", index=False)
meta_stats["top_topics"].to_csv(out_dir / "top_topics.csv", index=False)
meta_stats["subtypes"].to_csv(out_dir / "toxicity_subtypes.csv", index=False)

fig4 = plot_clusters_topics_and_subtypes(meta_stats)
save_figure(fig4, fig_dir / "04_topics_and_subtypes.png")
plt.show()
""",
            ),
            ("md", "## 6. Penanda Permukaan Teks dan Distribusi Panjang Karakter/Kata"),
            (
                "code",
                """text_stats = compute_text_markers_and_lengths(sample_df)
print("=== PENANDA TEKS YANG DIPERTAHANKAN UTUH ===")
display(text_stats["markers"])
print("\\n=== PERSENTIL PANJANG TEKS (KARAKTER & KATA) ===")
display(text_stats["lengths"])

text_stats["markers"].to_csv(out_dir / "text_markers.csv", index=False)
text_stats["lengths"].to_csv(out_dir / "text_lengths.csv", index=False)

fig5 = plot_text_markers_and_lengths(text_stats)
save_figure(fig5, fig_dir / "05_text_markers_and_lengths.png")
plt.show()
""",
            ),
            ("md", "## 7. Audit Panjang Token IndoBERTweet dan Rasio Truncation (>512)"),
            (
                "code",
                """tokenizer = load_pinned_tokenizer(cfg)
tok_audit = compute_tokenizer_length_audit(
    sample_df,
    tokenizer,
    max_length=int(cfg.model["max_length"]),
    batch_size=int(cfg.sample["tokenizer_batch_size"]),
)
print("=== RINGKASAN PANJANG TOKEN ===")
print(json.dumps(tok_audit["summary"], indent=2))
print("\\n=== RASIO PEMOTONGAN (>512 TOKEN) PER KUADRAN LABEL ===")
display(tok_audit["by_quadrant"])
tok_audit["by_quadrant"].to_csv(out_dir / "token_truncation_by_quadrant.csv", index=False)

fig6 = plot_token_length_distribution(tok_audit)
save_figure(fig6, fig_dir / "06_token_length_distribution.png")
plt.show()
""",
            ),
            ("md", "## 8. Simpan Laporan Agregat EDA dan Cek Integritas Output"),
            (
                "code",
                """eda_report = {
    "notebook": "01-eda",
    "aggregate_only": True,
    "mask_threshold": int(cfg.sample["mask_aggregate_counts_below"]),
    "provenance": provenance,
    "runtime": runtime_env,
    "validation_summary": {
        "is_valid": validation.is_valid,
        "total_rows": validation.total_rows,
        "anomaly_count": len(validation.anomalies),
        "warning_count": len(validation.warnings),
    },
    "sample_ledger": {k: v for k, v in sample_ledger.items() if k != "missing_text_rows"},
    "missing_text_row_indices": [m["row_id"] for m in sample_ledger["missing_text_rows"]],
    "correlations": label_stats["correlations"],
    "duplicate_and_spam_summary": meta_stats["summary"],
    "tokenization_audit": tok_audit["summary"],
}
write_json_atomic(out_dir / "eda_report.json", eda_report)

output_files = []
for path in sorted(out_dir.rglob("*")):
    if path.is_file():
        output_files.append(
            {
                "file": str(path.relative_to(out_dir)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
print("=== DAFTAR BERKAS KELUARAN EDA (AGREGAT SAJA) ===")
display(pd.DataFrame(output_files))
""",
            ),
        ]
    )


def _build_prepare_notebook() -> nbformat.NotebookNode:
    return _make_nb(
        "nb02-prep",
        [
            (
                "md",
                """# 02 — Prapemrosesan Data, Pembagian 5-Fold, dan Tokenisasi

Notebook ini membangun seluruh artefak siap latih secara terpadu dan deterministik sesuai Bab III proposal revisi 23 Desember 2026:

1. Validasi skema ketat 14 kolom & pemeriksaan nilai suara biner.
2. Ilustrasi nyata baris per baris (baris valid `1-1`, suara seri, teks `null` baris `10295`, normalisasi `group_key`).
3. Penyaringan sampel berpasangan akhir (**24.855 baris**) dengan *strict majority voting*.
4. Pembagian *5-fold* `StratifiedGroupKFold(shuffle=True, random_state=42)` pada pasangan label gabungan dan `group_key`.
5. Rotasi siklik **3 train / 1 validation / 1 test** dan perhitungan `class weight` (Persamaan 4) ketat dari *training fold* saja.
6. Pembangkitan 45 permutasi urutan latih deterministik bersama (`train_orders.npz`) untuk `(fold, seed, epoch)`.
7. Tokenisasi teks asli (tanpa pembersihan manual, tanpa padding statis, tanpa `token_type_ids`, batas 512 token).

Setiap langkah dilengkapi **printout hasil pemeriksaan** dan **visualisasi**. Seluruh artefak di `/kaggle/working/prepared/` bersifat **privat** dan tidak boleh dipublikasikan sebagai dataset publik.
""",
            ),
            ("md", "## 0. Bootstrap Repositori dan Konfigurasi"),
            ("code", BOOTSTRAP_CODE),
            (
                "code",
                """import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.data import (
    build_paired_sample,
    download_or_locate_raw_jsonl,
    read_jsonl,
    validate_raw_rows,
)
from indodiscourse_mtl.eda import compute_filtering_summary_df, plot_filtering_funnel
from indodiscourse_mtl.plotting import PALETTE, apply_plot_style, save_figure
from indodiscourse_mtl.splits import (
    assign_stratified_group_folds,
    build_rotation_table_and_class_weights,
    generate_deterministic_train_orders,
    plot_class_weights_per_fold,
    plot_cyclic_rotation_matrix,
    plot_fold_label_balance,
    train_order_key,
)
from indodiscourse_mtl.tokenization import (
    load_pinned_tokenizer,
    tokenize_sample_texts,
    verify_prepared_artifacts,
)
from indodiscourse_mtl.utils import collect_runtime_environment, sha256_file, write_json_atomic

pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 90)
pd.set_option("display.width", 140)

cfg = load_config(repo_root / "config" / "experiment.toml")
work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else (repo_root / "outputs")
out_dir = work_root / "prepared"
out_dir.mkdir(parents=True, exist_ok=True)
fig_dir = out_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

runtime_env = collect_runtime_environment(repo_root=repo_root)
print("=== KONFIGURASI UTAMA ===")
print(f"Dataset        : {cfg.dataset['repo_id']} @ {cfg.dataset['revision']}")
print(f"Tokenizer      : {cfg.model['repo_id']} @ {cfg.model['revision']}")
print(f"Seeds          : {cfg.training['seeds']}")
print(f"Epochs / steps : {cfg.training['epochs']} epoch / {cfg.training['total_training_steps']} langkah")
print(f"Output privat  : {out_dir}")
""",
            ),
            ("md", "## 1. Unduh Snapshot Kanonis dan Verifikasi SHA-256"),
            (
                "code",
                """raw_path, provenance = download_or_locate_raw_jsonl(
    cfg,
    cache_dir=cfg.sample["raw_cache_dir"],
    local_raw_dir=repo_root / "data" / "raw",
)
raw_rows = read_jsonl(raw_path)
print("=== PROVENANCE SUMBER ===")
print(json.dumps(provenance, indent=2))
print(f"Total baris terbaca: {len(raw_rows):,}")
""",
            ),
            ("md", "## 2. Validasi Skema Ketat 14 Kolom"),
            (
                "code",
                """validation = validate_raw_rows(raw_rows, cfg)
print(f"Status validasi : is_valid={validation.is_valid}")
print(f"Baris diperiksa : {validation.total_rows:,} / {validation.expected_rows:,}")
print(f"Anomali blocking: {len(validation.anomalies)}")
print(f"Peringatan      : {len(validation.warnings)}")
if not validation.is_valid:
    display(pd.DataFrame(validation.anomalies[:20]))
    raise RuntimeError("Validasi skema gagal; pembentukan sampel dibatalkan.")
if validation.warnings:
    print("\\nDaftar peringatan:")
    display(pd.DataFrame(validation.warnings))
write_json_atomic(out_dir / "validation_report.json", validation.to_dict())
""",
            ),
            ("md", "## 3. Bentuk Sampel Berpasangan & Ilustrasi Baris Nyata"),
            (
                "code",
                """sample_df, sample_ledger, row_examples = build_paired_sample(raw_rows, cfg)
_, funnel_df = compute_filtering_summary_df(validation, sample_ledger)

print("=== LEDGER PENYARINGAN ===")
display(funnel_df)

print("\\n=== ILUSTRASI 1: BARIS VALID (text_id='1-1', BAB III TABEL 2) ===")
print(json.dumps(row_examples["valid_example"], indent=2, ensure_ascii=False))

print("\\n=== ILUSTRASI 2: CONTOH BARIS SUARA SERI (DIKELUARKAN) ===")
print(json.dumps(row_examples["tied_example"], indent=2, ensure_ascii=False))

print("\\n=== ILUSTRASI 3: BARIS TEKS NULL/KOSONG (DIKELUARKAN) ===")
print(json.dumps(row_examples["missing_text_example"], indent=2, ensure_ascii=False))

print("\\n=== ILUSTRASI 4: KLASTER DUPLIKAT & NORMALISASI group_key ===")
dup_ex = row_examples["duplicate_cluster_example"]
if dup_ex:
    print(
        f"group_key={dup_ex['group_key']!r} | ukuran={dup_ex['cluster_size']} "
        f"| variasi_teks_asli={dup_ex['distinct_raw_texts']} "
        f"| variasi_label={dup_ex['distinct_label_pairs']}"
    )
    display(pd.DataFrame(dup_ex["rows"]))

assert len(sample_df) == int(cfg.dataset["expected_final_rows"]), (
    f"Jumlah sampel {len(sample_df)} != target Bab III {cfg.dataset['expected_final_rows']}"
)
assert sample_df["group_key"].nunique() == int(cfg.dataset["expected_unique_clusters"]), (
    "Jumlah group_key unik tidak cocok dengan Bab III"
)

fig1 = plot_filtering_funnel(sample_ledger)
save_figure(fig1, fig_dir / "01_filtering_funnel.png")
plt.show()
""",
            ),
            ("md", "## 4. Audit Klaster Duplikat dan Integritas Teks Asli"),
            (
                "code",
                """vc = sample_df["group_key"].value_counts()
dup_keys = vc[vc > 1].index
dup_df = sample_df[sample_df["group_key"].isin(dup_keys)]
conflict_n = int((dup_df.groupby("group_key")["joint_label"].nunique() > 1).sum())

print(f"Total baris sampel akhir       : {len(sample_df):,}")
print(f"Teks asli unik (exact match)   : {sample_df['text'].nunique():,}")
print(f"Klaster group_key unik         : {len(vc):,}")
print(f"Klaster berisi >1 baris        : {len(dup_keys):,} ({len(dup_df):,} baris)")
print(f"Klaster dengan konflik label   : {conflict_n:,}")
print(f"Baris noise/spam dipertahankan : {int(sample_df['is_noise_or_spam'].sum()):,}")
print("Teks asli dipertahankan 100% tanpa pembersihan manual.")

apply_plot_style()
cats = ["Ukuran 1\\n(unik)", "Ukuran 2", "Ukuran 3–5", "Ukuran >5"]
counts = [
    int((vc == 1).sum()),
    int((vc == 2).sum()),
    int(((vc >= 3) & (vc <= 5)).sum()),
    int((vc > 5).sum()),
]
fig2, ax = plt.subplots(figsize=(7.8, 3.8))
bars = ax.bar(cats, counts, color=[PALETTE["blue"], PALETTE["sky"], PALETTE["orange"], PALETTE["vermilion"]])
for bar, val in zip(bars, counts):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        val + max(counts) * 0.02,
        f"{val:,}",
        ha="center",
        va="bottom",
        fontsize=9,
    )
ax.set_ylabel("Jumlah klaster group_key")
ax.set_title("Distribusi Ukuran Klaster group_key (Pencegahan Data Leakage)")
ax.set_ylim(0, max(counts) * 1.18)
fig2.tight_layout()
save_figure(fig2, fig_dir / "02_cluster_size_distribution.png")
plt.show()
""",
            ),
            ("md", "## 5. Pembagian 5-Fold StratifiedGroupKFold (Bab III Tabel 4)"),
            (
                "code",
                """folds_df, fold_summary_df = assign_stratified_group_folds(
    sample_df,
    n_splits=int(cfg.split["folds"]),
    shuffle=bool(cfg.split["shuffle"]),
    random_state=int(cfg.split["random_state"]),
)
print("=== JUMLAH PASANGAN LABEL PER FOLD (STRATIFIED GROUP 5-FOLD) ===")
display(fold_summary_df)
fold_summary_df.to_csv(out_dir / "fold_summary.csv", index=False)

# Pastikan tidak ada satu pun group_key yang bocor lintas fold
max_folds_per_group = int(folds_df.groupby("group_key")["fold"].nunique().max())
print(f"Maksimum fold per group_key: {max_folds_per_group} (wajib == 1)")
assert max_folds_per_group == 1

fig3 = plot_fold_label_balance(fold_summary_df)
save_figure(fig3, fig_dir / "03_fold_label_balance.png")
plt.show()
""",
            ),
            ("md", "## 6. Rotasi Siklik 3 Train / 1 Val / 1 Test dan Class Weight (Eq. 4)"),
            (
                "code",
                """rotation_df, weights_by_fold = build_rotation_table_and_class_weights(
    folds_df,
    n_splits=int(cfg.split["folds"]),
)
print("=== ROTASI SIKLIK DAN CLASS WEIGHT DARI TRAINING FOLD SAJA ===")
display(rotation_df)
rotation_df.to_csv(out_dir / "rotation_and_weights.csv", index=False)

fig4 = plot_cyclic_rotation_matrix(n_splits=int(cfg.split["folds"]))
save_figure(fig4, fig_dir / "04_cyclic_rotation_matrix.png")
plt.show()

fig5 = plot_class_weights_per_fold(weights_by_fold)
save_figure(fig5, fig_dir / "05_class_weights_per_fold.png")
plt.show()
""",
            ),
            ("md", "## 7. Pembangkitan Urutan Latih Deterministik Bersama (45 Permutasi)"),
            (
                "code",
                """train_orders = generate_deterministic_train_orders(
    folds_df,
    seeds=tuple(int(s) for s in cfg.training["seeds"]),
    epochs=int(cfg.training["epochs"]),
    n_splits=int(cfg.split["folds"]),
)
print(f"Total permutasi urutan latih tersimpan: {len(train_orders)} (harus 5 × 3 × 3 = 45)")
assert len(train_orders) == 45

# Verifikasi bijeksi dan kesamaan ukuran train fold
for k in range(1, 6):
    expected_set = set(
        folds_df.index[folds_df["fold"].isin(weights_by_fold[str(k)]["train_folds"])].tolist()
    )
    for s in cfg.training["seeds"]:
        for e in range(1, int(cfg.training["epochs"]) + 1):
            arr = train_orders[train_order_key(k, int(s), e)]
            assert len(arr) == len(expected_set)
            assert set(arr.tolist()) == expected_set

print("Verifikasi bijeksi semua 45 permutasi: LULUS")
print("Contoh 10 indeks pertama Fold 1, Epoch 1:")
for s in cfg.training["seeds"]:
    arr = train_orders[train_order_key(1, int(s), 1)]
    print(f"  seed={s}: {arr[:10].tolist()}")
""",
            ),
            ("md", "## 8. Tokenisasi IndoBERTweet (Tanpa Padding Statis & Tanpa token_type_ids)"),
            (
                "code",
                """tokenizer = load_pinned_tokenizer(cfg)
tokens_df, tok_report = tokenize_sample_texts(
    sample_df,
    tokenizer,
    max_length=int(cfg.model["max_length"]),
    batch_size=int(cfg.sample["tokenizer_batch_size"]),
)
print("=== LAPORAN TOKENISASI ===")
print(json.dumps(tok_report, indent=2))

# Tampilkan contoh 1 hasil tokenisasi (baris pertama sesuai row_id)
sample_0 = sample_df.sort_values("row_id").iloc[0]
tok_0 = tokens_df.iloc[0]
print("\\n=== CONTOH 1 HASIL TOKENISASI ===")
print(f"row_id={sample_0['row_id']} | text_id={sample_0['text_id']}")
print(f"Teks asli      : {sample_0['text']}")
print(f"token_length   : {tok_0['token_length']} (truncated={tok_0['is_truncated']})")
print(f"input_ids[:20] : {tok_0['input_ids'][:20]}")
print(f"mask[:20]      : {tok_0['attention_mask'][:20]}")

# Visualisasi distribusi panjang token per fold dan status pemotongan
merged_tok = pd.DataFrame(
    {
        "fold": folds_df["fold"],
        "token_length": tokens_df["token_length"],
        "is_truncated": tokens_df["is_truncated"],
    }
)
trunc_by_fold = merged_tok.groupby("fold", as_index=False).agg(
    rows=("token_length", "size"),
    mean_len=("token_length", "mean"),
    truncated=("is_truncated", "sum"),
)
print("\\n=== RINGKASAN PANJANG TOKEN PER FOLD ===")
display(trunc_by_fold)

apply_plot_style()
fig6, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
axes[0].hist(tokens_df["token_length"], bins=40, color=PALETTE["navy"], edgecolor="white", lw=0.4)
axes[0].axvline(
    int(cfg.model["max_length"]),
    color=PALETTE["vermilion"],
    linestyle="--",
    lw=1.5,
    label=f"max_length={cfg.model['max_length']} (terpotong: {tok_report['truncated_rows']:,})",
)
axes[0].set_xlabel("Panjang token pasca-truncation")
axes[0].set_ylabel("Jumlah baris")
axes[0].set_title("Distribusi Panjang Token Siap Latih")
axes[0].legend()

axes[1].bar(
    [f"Fold {int(k)}" for k in trunc_by_fold["fold"]],
    trunc_by_fold["truncated"],
    color=PALETTE["orange"],
    edgecolor="#343A40",
    lw=0.6,
)
for idx, val in enumerate(trunc_by_fold["truncated"]):
    axes[1].text(idx, val + 2, f"{int(val)}", ha="center", va="bottom", fontsize=9)
axes[1].set_ylabel("Jumlah teks terpotong (>512 token)")
axes[1].set_title("Keseimbangan Teks Terpotong Antar-Fold")
axes[1].set_ylim(0, max(trunc_by_fold["truncated"].max() * 1.25, 10))
fig6.tight_layout()
save_figure(fig6, fig_dir / "06_tokenized_lengths_by_fold.png")
plt.show()
""",
            ),
            ("md", "## 9. Simpan Artefak Privat dan Verifikasi Manifest SHA-256"),
            (
                "code",
                """sample_path = out_dir / "sample.parquet"
folds_path = out_dir / "fold_assignments.parquet"
weights_path = out_dir / "rotation_and_weights.json"
orders_path = out_dir / "train_orders.npz"
tokens_path = out_dir / "tokenized_inputs.parquet"

sample_sorted = sample_df.sort_values("row_id").reset_index(drop=True)
folds_sorted = folds_df.sort_values("row_id").reset_index(drop=True)
tokens_sorted = tokens_df.sort_values("row_id").reset_index(drop=True)

sample_sorted.to_parquet(sample_path, index=False)
folds_sorted.to_parquet(folds_path, index=False)
write_json_atomic(weights_path, weights_by_fold)
np.savez_compressed(orders_path, **train_orders)
tokens_sorted.to_parquet(tokens_path, index=False)

artifact_files = [sample_path, folds_path, weights_path, orders_path, tokens_path]
artifacts_meta = {
    path.name: {
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }
    for path in artifact_files
}

manifest = {
    "status": "ready",
    "proposal_date": cfg.experiment["proposal_date"],
    "expected_rows": int(len(sample_sorted)),
    "unique_group_keys": int(sample_sorted["group_key"].nunique()),
    "provenance": provenance,
    "sample_ledger": {k: v for k, v in sample_ledger.items() if k != "missing_text_rows"},
    "missing_text_row_indices": [m["row_id"] for m in sample_ledger["missing_text_rows"]],
    "tokenization": tok_report,
    "runtime": runtime_env,
    "artifacts": artifacts_meta,
    "config": cfg.raw,
}
write_json_atomic(out_dir / "prep_manifest.json", manifest)

verified = verify_prepared_artifacts(out_dir)
print(f"=== VERIFIKASI ARTEFAK SIAP LATIH: status={verified['status']} ===")
display(
    pd.DataFrame(
        [
            {"file": name, "size_mb": round(meta["size_bytes"] / (1024**2), 2), "sha256": meta["sha256"]}
            for name, meta in artifacts_meta.items()
        ]
    )
)
""",
            ),
        ]
    )


def _build_smoke_test_notebook() -> nbformat.NotebookNode:
    return _make_nb(
        "nb03-smoke",
        [
            (
                "md",
                """# 03 — Uji Coba Teknis (Smoke Test GPU)

Notebook ini menjalankan uji coba singkat yang **dikecualikan dari hasil akhir** (`included_in_results = False`) pada potongan terstratifikasi Fold 1 (160 train / 64 val / 64 test, 1 epoch, kondisi `stl_toxicity`, `stl_polarization`, dan `mtl_lambda_05`).

Tujuannya adalah memverifikasi alur FP16/FP32, penggunaan `GradScaler`, puncak memori VRAM, serta memperkirakan durasi komputasi untuk 1 sesi, 1 fold (15 sesi), dan seluruh 75 sesi di Kaggle GPU.
""",
            ),
            ("md", "## 0. Bootstrap Repositori dan Verifikasi GPU"),
            ("code", BOOTSTRAP_CODE),
            (
                "code",
                """import json
from pathlib import Path

import pandas as pd
import torch
from IPython.display import display

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.tokenization import verify_prepared_artifacts
from indodiscourse_mtl.training import run_smoke_test
from indodiscourse_mtl.utils import find_kaggle_input

cfg = load_config(repo_root / "config" / "experiment.toml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device aktif: {device}")
if device.type == "cuda":
    props = torch.cuda.get_device_properties(0)
    print(f"GPU: {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB")

search_roots = [Path("/kaggle/input"), repo_root / "outputs"]
matches = find_kaggle_input("prep_manifest.json", search_roots=search_roots)
if len(matches) != 1:
    raise RuntimeError(f"Harus ditemukan tepat 1 prep_manifest.json, ditemukan: {matches}")
prep_dir = matches[0].parent
manifest = verify_prepared_artifacts(prep_dir)
print(f"Upstream terverifikasi: {prep_dir} ({manifest['expected_rows']:,} baris)")

work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else (repo_root / "outputs")
out_dir = work_root / "smoke_test"
""",
            ),
            ("md", "## 1. Eksekusi Smoke Test dan Proyeksi Waktu 75 Sesi"),
            (
                "code",
                """smoke_df, smoke_report = run_smoke_test(
    prep_dir=prep_dir,
    output_dir=out_dir,
    cfg=cfg,
    repo_root=repo_root,
    device=device,
    show_progress=True,
)
print("=== HASIL SMOKE TEST (DIKECUALIKAN DARI HASIL SKRIPSI) ===")
display(smoke_df)
print("\\n=== ESTIMASI WAKTU KOMPUTASI ===")
print(f"Rata-rata 1 sesi penuh (2.799 langkah) : {smoke_report['estimated_full_run_min']} menit")
print(f"Estimasi 1 fold (15 sesi)              : {smoke_report['estimated_fold_15_runs_hours']} jam")
print(f"Estimasi total (75 sesi)               : {smoke_report['estimated_total_75_runs_hours']} jam")
print(json.dumps(smoke_report["runtime"]["gpu"], indent=2))
""",
            ),
        ]
    )


def _build_train_fold_notebook(fold_k: int) -> nbformat.NotebookNode:
    return _make_nb(
        f"nb04-f{fold_k}",
        [
            (
                "md",
                f"""# 04 — Pelatihan Model Fold {fold_k} (15 Sesi)

Notebook ini melatih seluruh **5 kondisi × 3 seed = 15 sesi** pada **Putaran/Fold {fold_k}** menggunakan rotasi siklik Bab III (3 train = 14.913, 1 validation = 4.971, 1 test = 4.971):

- `stl_toxicity`, `stl_polarization`
- `mtl_lambda_03` (λ = 0,3), `mtl_lambda_05` (λ = 0,5), `mtl_lambda_07` (λ = 0,7)
- Seeds: `42`, `43`, `44` | 3 epoch | 2.799 langkah pembaruan

Bobot model (*checkpoint*) dihapus otomatis setelah prediksi validasi dan OOF *test* disimpan beserta SHA-256 (`checkpoint_retention = "delete_after_oof_saved"`). Notebook mendukung *resume* berbasis sesi selesai (`RESUME_FROM_DIRS`).
""",
            ),
            ("md", "## 0. Parameter Pelatihan Fold"),
            (
                "code",
                f"""FOLD = {fold_k}
CONDITIONS_FILTER = None  # Misal: ["stl_toxicity", "stl_polarization"] untuk batch parsial
SEEDS_FILTER = None       # Misal: [42, 43]
RESUME_FROM_DIRS = []     # Tambahkan path folder output lama jika melanjutkan run yang terputus
SHOW_PROGRESS = True      # Progress bar tqdm (step/epoch/session + ETA fold)
""",
            ),
            ("md", "## 1. Bootstrap Repositori dan Verifikasi Input"),
            ("code", BOOTSTRAP_CODE),
            (
                "code",
                """from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from IPython.display import display

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.plotting import PALETTE, apply_plot_style, save_figure
from indodiscourse_mtl.tokenization import verify_prepared_artifacts
from indodiscourse_mtl.training import run_fold_experiments
from indodiscourse_mtl.utils import find_kaggle_input, read_json

cfg = load_config(repo_root / "config" / "experiment.toml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | FOLD = {FOLD}")

search_roots = [Path("/kaggle/input"), repo_root / "outputs"]
matches = find_kaggle_input("prep_manifest.json", search_roots=search_roots)
if len(matches) != 1:
    raise RuntimeError(f"Harus ditemukan tepat 1 prep_manifest.json, ditemukan: {matches}")
prep_dir = matches[0].parent
verify_prepared_artifacts(prep_dir)

weights_all = read_json(prep_dir / "rotation_and_weights.json")
fold_info = weights_all[str(FOLD)]
print("=== INFORMASI ROTASI & CLASS WEIGHT FOLD INI ===")
print(f"train_folds = {fold_info['train_folds']} ({fold_info['train_rows']:,} baris)")
print(f"val_fold    = {fold_info['val_fold']} ({fold_info['val_rows']:,} baris)")
print(f"test_fold   = {fold_info['test_fold']} ({fold_info['test_rows']:,} baris)")
print(f"class_weights = {fold_info['class_weights']}")

work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else (repo_root / "outputs")
out_dir = work_root / f"fold_{FOLD}"
""",
            ),
            ("md", f"## 2. Jalankan 15 Sesi Pelatihan Fold {fold_k}"),
            (
                "code",
                """import time
from datetime import datetime, timedelta

from tqdm.auto import tqdm

from indodiscourse_mtl.training import format_duration

fold_t0 = time.perf_counter()
trained_secs = []


def _log_progress(idx, total, manifest, resumed):
    status = "RESUMED" if resumed else "TRAINED"
    if not resumed:
        trained_secs.append(float(manifest["elapsed_sec"]))
    remaining = total - idx
    if remaining == 0:
        eta_str = "selesai"
    elif trained_secs:
        eta_sec = (sum(trained_secs) / len(trained_secs)) * remaining
        finish_str = (datetime.now() + timedelta(seconds=eta_sec)).strftime("%H:%M")
        eta_str = f"{format_duration(eta_sec)} (est. selesai ~{finish_str})"
    else:
        eta_str = "menghitung..."
    elapsed_fold = format_duration(time.perf_counter() - fold_t0)
    v_tox = manifest["val_metrics"].get("toxicity", {}).get("macro_f1")
    v_pol = manifest["val_metrics"].get("polarization", {}).get("macro_f1")
    parts = []
    if v_tox is not None:
        parts.append(f"val_tox={v_tox:.4f}")
    if v_pol is not None:
        parts.append(f"val_pol={v_pol:.4f}")
    tqdm.write(
        f"[{idx:02d}/{total:02d}] {status:7s} {manifest['run_id']} | "
        f"best_ep={manifest['best_epoch']} | steps={manifest['optimizer_steps']} "
        f"(ovf={manifest['overflow_steps']}) | {' '.join(parts)} | "
        f"sesi={format_duration(manifest['elapsed_sec'])} | "
        f"fold={elapsed_fold} | eta={eta_str} | vram={manifest['peak_vram_gb']:.2f}GB"
    )


summary_df, fold_manifest = run_fold_experiments(
    fold=FOLD,
    prep_dir=prep_dir,
    output_dir=out_dir,
    cfg=cfg,
    conditions=CONDITIONS_FILTER,
    seeds=SEEDS_FILTER,
    resume_dirs=RESUME_FROM_DIRS,
    repo_root=repo_root,
    device=device,
    progress_callback=_log_progress,
    show_progress=SHOW_PROGRESS,
)

print(f"\\n=== RINGKASAN FOLD {FOLD} ({fold_manifest['runs_completed']} sesi selesai) ===")
display(summary_df)
print(f"Total waktu fold {FOLD}: {format_duration(fold_manifest['total_elapsed_sec'])}")
print(f"File progres live tersimpan di: {out_dir / f'fold_{FOLD}_progress.json'}")
""",
            ),
            ("md", f"## 3. Visualisasi Kurva Validasi dan Ringkasan Skor Fold {fold_k}"),
            (
                "code",
                """apply_plot_style()
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
for ax, task_col, title in zip(
    axes, ("test_tox_f1", "test_pol_f1"), ("Toksisitas (OOF Test)", "Polarisasi (OOF Test)")
):
    sub = summary_df.dropna(subset=[task_col])
    grouped = sub.groupby("condition")[task_col].agg(["mean", "std"]).reset_index()
    ax.bar(
        grouped["condition"],
        grouped["mean"],
        yerr=grouped["std"].fillna(0.0),
        capsize=4,
        color=PALETTE["blue"],
        edgecolor="#343A40",
        lw=0.6,
    )
    ax.set_ylabel("Macro-F1 (rata-rata ± SD, 3 seed)")
    ax.set_title(f"Fold {FOLD} — {title}")
    ax.tick_params(axis="x", rotation=22)
fig.tight_layout()
save_figure(fig, out_dir / f"fold_{FOLD}_comparison.png")
plt.show()

# Kurva validasi per epoch dari setiap run_manifest.json
fig2, axes2 = plt.subplots(1, 2, figsize=(11.4, 4.1))
for _, row in summary_df.iterrows():
    m = read_json(out_dir / row["run_id"] / "run_manifest.json")
    eps = [h["epoch"] for h in m["epoch_history"]]
    losses = [h["train_loss"] for h in m["epoch_history"]]
    scores = [h["val_selection_score"] for h in m["epoch_history"]]
    axes2[0].plot(eps, losses, marker="o", alpha=0.65)
    axes2[1].plot(eps, scores, marker="o", alpha=0.65)
axes2[0].set_title(f"Fold {FOLD} — Kurva Training Loss")
axes2[0].set_xlabel("Epoch")
axes2[0].set_ylabel("Rata-rata weighted CE loss")
axes2[1].set_title(f"Fold {FOLD} — Skor Seleksi Validasi")
axes2[1].set_xlabel("Epoch")
axes2[1].set_ylabel("Validation macro-F1 (MTL: mean 2 tugas)")
fig2.tight_layout()
save_figure(fig2, out_dir / f"fold_{FOLD}_learning_curves.png")
plt.show()
""",
            ),
        ]
    )


def _build_eval_notebook() -> nbformat.NotebookNode:
    return _make_nb(
        "nb05-eval",
        [
            (
                "md",
                """# 05 — Evaluasi Lengkap, Pemilihan λ*_k, Paired Cluster Bootstrap, dan Error Analysis

Notebook ini menggabungkan keluaran dari **Fold 1 hingga Fold 5 (total 75 sesi pelatihan)** untuk menjalankan seluruh evaluasi pada Bab III Subbab 3.4:

1. Verifikasi kelengkapan 75/75 sesi dan cakupan prediksi *out-of-fold* (OOF) 24.855 baris tanpa duplikasi.
2. Pemilihan `λ*_k` per fold berdasarkan rata-rata *validation macro-F1* dua tugas atas tiga *seed* (prioritas seri: `0,5 → 0,7 → 0,3`).
3. Ringkasan deskriptif OOF seluruh 5 kondisi dan `MTL(λ*_k)`.
4. Perhitungan 15 selisih berpasangan `Δ_{k,s,t} = MTL(λ*_k) − STL(t)` per tugas.
5. Uji signifikansi **paired cluster bootstrap** (`B = 10.000`, `seed = 42`, Algoritma 2) dan *95% confidence interval*.
6. *Confusion matrix* OOF penuh (24.855 baris per seed dan rata-rata 3 seed).
7. *Error analysis* deskriptif pada empat kuadran label `(0,0)`, `(0,1)`, `(1,0)`, dan `(1,1)` (dihitung per seed lalu dirata-rata 3 seed).
""",
            ),
            ("md", "## 0. Bootstrap Repositori dan Verifikasi Input 5 Fold"),
            ("code", BOOTSTRAP_CODE),
            (
                "code",
                """import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from indodiscourse_mtl.config import load_config
from indodiscourse_mtl.evaluation import (
    build_selected_oof_dataframe,
    compute_oof_confusion_matrices,
    compute_paired_deltas,
    compute_quadrant_error_analysis,
    discover_and_verify_all_runs,
    plot_bootstrap_ci_distributions,
    plot_condition_macro_f1_comparison,
    plot_lambda_validation_tradeoff,
    plot_oof_confusion_matrices,
    plot_quadrant_error_rates,
    run_paired_cluster_bootstrap,
    select_best_lambda_per_fold,
    summarize_oof_metrics,
)
from indodiscourse_mtl.plotting import save_figure
from indodiscourse_mtl.tokenization import verify_prepared_artifacts
from indodiscourse_mtl.utils import find_kaggle_input, sha256_file, write_json_atomic

pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 140)

cfg = load_config(repo_root / "config" / "experiment.toml")
search_roots = [Path("/kaggle/input"), repo_root / "outputs"]
prep_matches = find_kaggle_input("prep_manifest.json", search_roots=search_roots)
if len(prep_matches) != 1:
    raise RuntimeError(f"Harus ditemukan tepat 1 prep_manifest.json, ditemukan: {prep_matches}")
prep_dir = prep_matches[0].parent
verify_prepared_artifacts(prep_dir)
folds_df = pd.read_parquet(prep_dir / "fold_assignments.parquet").sort_values("row_id").reset_index(drop=True)

run_records, oof_preds = discover_and_verify_all_runs(search_roots, folds_df, cfg)
print(f"VERIFIKASI LULUS: {len(run_records)}/75 sesi lengkap dengan cakupan OOF 24.855 baris.")

work_root = Path("/kaggle/working") if Path("/kaggle/working").exists() else (repo_root / "outputs")
out_dir = work_root / "evaluation"
fig_dir = out_dir / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)
""",
            ),
            ("md", "## 1. Pemilihan λ*_k per Fold dari Validation Set (Persamaan 11)"),
            (
                "code",
                """tie_break = tuple(float(v) for v in cfg.evaluation["lambda_tie_break"])
folds_tuple = tuple(range(1, int(cfg.split["folds"]) + 1))
seeds_tuple = tuple(int(s) for s in cfg.training["seeds"])

lam_df, selected_lambda_map, val_breakdown_df = select_best_lambda_per_fold(
    run_records,
    folds=folds_tuple,
    seeds=seeds_tuple,
    tie_break=tie_break,
)
print("=== PEMILIHAN λ*_k PER FOLD (DATA VALIDASI SAJA) ===")
display(lam_df)
print("\\n=== RINCIAN VALIDATION MACRO-F1 PER λ DAN FOLD ===")
display(val_breakdown_df)

lam_df.to_csv(out_dir / "lambda_selection_per_fold.csv", index=False)
val_breakdown_df.to_csv(out_dir / "validation_lambda_breakdown.csv", index=False)

fig1 = plot_lambda_validation_tradeoff(val_breakdown_df)
save_figure(fig1, fig_dir / "01_lambda_validation_tradeoff.png")
plt.show()
""",
            ),
            ("md", "## 2. Ringkasan Deskriptif OOF (15 Pasangan Fold × Seed)"),
            (
                "code",
                """summary_df, per_run_df = summarize_oof_metrics(run_records, selected_lambda_map)
deltas_df = compute_paired_deltas(
    run_records, selected_lambda_map, folds=folds_tuple, seeds=seeds_tuple
)
print("=== RINGKASAN OOF SELURUH KONDISI + MTL(λ*_k) ===")
display(summary_df)
print("\\n=== 15 SELISIH BERPASANGAN MTL(λ*_k) - STL PER TUGAS ===")
display(deltas_df)

summary_df.to_csv(out_dir / "oof_summary_metrics.csv", index=False)
per_run_df.to_csv(out_dir / "oof_per_run_metrics.csv", index=False)
deltas_df.to_csv(out_dir / "paired_deltas_15_pairs.csv", index=False)

fig2 = plot_condition_macro_f1_comparison(summary_df)
save_figure(fig2, fig_dir / "02_oof_condition_comparison.png")
plt.show()
""",
            ),
            ("md", "## 3. Uji Signifikansi Paired Cluster Bootstrap (B = 10.000, Algoritma 2)"),
            (
                "code",
                """boot_summary_df, boot_dists = run_paired_cluster_bootstrap(
    oof_preds,
    selected_lambda_map,
    folds=folds_tuple,
    seeds=seeds_tuple,
    resamples=int(cfg.evaluation["bootstrap_resamples"]),
    seed=int(cfg.evaluation["bootstrap_seed"]),
    confidence_level=float(cfg.evaluation["confidence_level"]),
)
print("=== HASIL PAIRED CLUSTER BOOTSTRAP 95% CI ===")
display(boot_summary_df)
boot_summary_df.to_csv(out_dir / "paired_cluster_bootstrap.csv", index=False)
np.savez_compressed(out_dir / "bootstrap_distributions.npz", **boot_dists)

fig3 = plot_bootstrap_ci_distributions(boot_summary_df, boot_dists)
save_figure(fig3, fig_dir / "03_bootstrap_ci_distributions.png")
plt.show()
""",
            ),
            ("md", "## 4. Confusion Matrix OOF Penuh (24.855 Baris)"),
            (
                "code",
                """aligned_oof_df = build_selected_oof_dataframe(
    oof_preds, selected_lambda_map, folds=folds_tuple, seeds=seeds_tuple
)
cm_dict = compute_oof_confusion_matrices(aligned_oof_df, seeds=seeds_tuple)
print("=== CONFUSION MATRIX OOF (PER SEED & RATA-RATA 3 SEED) ===")
print(json.dumps(cm_dict, indent=2))
write_json_atomic(out_dir / "oof_confusion_matrices.json", cm_dict)

fig4 = plot_oof_confusion_matrices(cm_dict)
save_figure(fig4, fig_dir / "04_oof_confusion_matrices.png")
plt.show()
""",
            ),
            ("md", "## 5. Error Analysis Empat Kuadran Label (Rata-Rata 3 Seed)"),
            (
                "code",
                """quad_mean_df, quad_per_seed_df = compute_quadrant_error_analysis(
    aligned_oof_df, seeds=seeds_tuple
)
print("=== ERROR ANALYSIS KUADRAN (RATA-RATA 3 SEED) ===")
display(quad_mean_df)
print("\\n=== ERROR ANALYSIS KUADRAN (RINCIAN PER SEED) ===")
display(quad_per_seed_df)

quad_mean_df.to_csv(out_dir / "quadrant_error_analysis_mean.csv", index=False)
quad_per_seed_df.to_csv(out_dir / "quadrant_error_analysis_per_seed.csv", index=False)

fig5 = plot_quadrant_error_rates(quad_mean_df)
save_figure(fig5, fig_dir / "05_quadrant_error_rates.png")
plt.show()
""",
            ),
            ("md", "## 6. Simpan Manifest Evaluasi Akhir"),
            (
                "code",
                """eval_manifest = {
    "status": "completed",
    "runs_verified": len(run_records),
    "selected_lambda_by_fold": {str(k): v for k, v in selected_lambda_map.items()},
    "bootstrap_summary": boot_summary_df.to_dict(orient="records"),
    "files": {
        str(p.relative_to(out_dir)): {
            "sha256": sha256_file(p),
            "size_bytes": int(p.stat().st_size),
        }
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != "evaluation_manifest.json"
    },
}
write_json_atomic(out_dir / "evaluation_manifest.json", eval_manifest)
print(f"Evaluasi selesai dan tersimpan di {out_dir}")
""",
            ),
        ]
    )


def build_all_artifacts() -> dict[Path, str]:
    """Return mapping of repo-relative file path -> exact UTF-8 LF text content."""
    specs: list[tuple[str, str, str, nbformat.NotebookNode, bool, list[str]]] = [
        (
            "01-eda",
            "indodiscourse-01-eda",
            "IndoDiscourse 01 - Exploratory Data Analysis",
            _build_eda_notebook(),
            False,
            [],
        ),
        (
            "02-prepare-data-splits",
            "indodiscourse-02-prepare-data-splits",
            "IndoDiscourse 02 - Data Prep Splits and Tokenization",
            _build_prepare_notebook(),
            False,
            [],
        ),
        (
            "03-smoke-test",
            "indodiscourse-03-smoke-test",
            "IndoDiscourse 03 - GPU Smoke Test",
            _build_smoke_test_notebook(),
            True,
            [f"{KAGGLE_USER}/indodiscourse-02-prepare-data-splits"],
        ),
    ]
    for k in range(1, 6):
        specs.append(
            (
                f"04-train-fold{k}",
                f"indodiscourse-04-train-fold{k}",
                f"IndoDiscourse 04 - Train Fold {k} (15 Runs)",
                _build_train_fold_notebook(k),
                True,
                [f"{KAGGLE_USER}/indodiscourse-02-prepare-data-splits"],
            )
        )
    specs.append(
        (
            "05-eval-analysis",
            "indodiscourse-05-eval-analysis",
            "IndoDiscourse 05 - Evaluation Bootstrap and Error Analysis",
            _build_eval_notebook(),
            False,
            [
                f"{KAGGLE_USER}/indodiscourse-02-prepare-data-splits",
                *[f"{KAGGLE_USER}/indodiscourse-04-train-fold{k}" for k in range(1, 6)],
            ],
        )
    )

    outputs: dict[Path, str] = {}
    for folder, slug, title, nb, enable_gpu, kernel_sources in specs:
        code_file = f"{slug.replace('-', '_')}.ipynb"
        nb_rel = Path("notebooks") / folder / code_file
        meta_rel = Path("notebooks") / folder / "kernel-metadata.json"

        nb_text = nbformat.writes(nb)
        if not nb_text.endswith("\n"):
            nb_text += "\n"
        meta = _kernel_meta(
            slug=slug,
            title=title,
            code_file=code_file,
            enable_gpu=enable_gpu,
            kernel_sources=kernel_sources,
        )
        meta_text = json.dumps(meta, indent=2) + "\n"
        outputs[nb_rel] = nb_text.replace("\r\n", "\n")
        outputs[meta_rel] = meta_text.replace("\r\n", "\n")

    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated notebooks match files on disk without rewriting.",
    )
    args = parser.parse_args()

    artifacts = build_all_artifacts()
    if args.check:
        mismatches: list[str] = []
        for rel_path, expected in artifacts.items():
            full = REPO_ROOT / rel_path
            if not full.is_file():
                mismatches.append(f"MISSING: {rel_path}")
                continue
            actual = full.read_text(encoding="utf-8")
            if actual != expected:
                mismatches.append(f"DIFF: {rel_path}")
        if mismatches:
            print("Notebook generation check FAILED:", file=sys.stderr)
            for item in mismatches:
                print(f"  - {item}", file=sys.stderr)
            return 1
        print(f"Notebook check passed ({len(artifacts)} files verified).")
        return 0

    for rel_path, content in artifacts.items():
        full = REPO_ROOT / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        with full.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
    print(f"Generated {len(artifacts)} notebook and metadata files under {NOTEBOOKS_DIR}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
