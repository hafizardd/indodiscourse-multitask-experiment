"""Scaffold, TOML, notebook AST, metadata DAG, and generator-sync checks."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import nbformat

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_ROOT = REPO_ROOT / "notebooks"

EXPECTED_KERNELS = {
    "01-eda": (False, []),
    "02-prepare-data-splits": (False, []),
    "03-smoke-test": (True, ["lituldust/indodiscourse-02-prepare-data-splits"]),
    "04-train-fold1": (True, ["lituldust/indodiscourse-02-prepare-data-splits"]),
    "04-train-fold2": (True, ["lituldust/indodiscourse-02-prepare-data-splits"]),
    "04-train-fold3": (True, ["lituldust/indodiscourse-02-prepare-data-splits"]),
    "04-train-fold4": (True, ["lituldust/indodiscourse-02-prepare-data-splits"]),
    "04-train-fold5": (True, ["lituldust/indodiscourse-02-prepare-data-splits"]),
    "05-eval-analysis": (
        False,
        [
            "lituldust/indodiscourse-02-prepare-data-splits",
            "lituldust/indodiscourse-04-train-fold1",
            "lituldust/indodiscourse-04-train-fold2",
            "lituldust/indodiscourse-04-train-fold3",
            "lituldust/indodiscourse-04-train-fold4",
            "lituldust/indodiscourse-04-train-fold5",
        ],
    ),
}


def test_toml_files_parse_cleanly() -> None:
    for rel in ("pyproject.toml", "config/experiment.toml"):
        with (REPO_ROOT / rel).open("rb") as stream:
            tomllib.load(stream)


def test_old_kaggle_directory_removed() -> None:
    assert not (REPO_ROOT / "kaggle").exists()


def test_all_notebooks_and_metadata_valid() -> None:
    for folder, (expect_gpu, expect_sources) in EXPECTED_KERNELS.items():
        kdir = NOTEBOOKS_ROOT / folder
        meta_path = kdir / "kernel-metadata.json"
        assert meta_path.is_file(), f"Missing {meta_path}"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        assert meta["id"].startswith("lituldust/")
        assert meta["kernel_type"] == "notebook"
        assert meta["is_private"] == "true"
        assert meta["enable_internet"] == "true"
        assert meta["enable_gpu"] == ("true" if expect_gpu else "false")
        assert meta["dataset_sources"] == []
        assert meta["kernel_sources"] == expect_sources

        nb_path = kdir / meta["code_file"]
        assert nb_path.is_file(), f"Missing {nb_path}"
        nb = nbformat.read(nb_path, as_version=4)
        for idx, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                assert cell.outputs == [], f"{nb_path.name} cell {idx} has saved outputs"
                assert cell.execution_count is None, f"{nb_path.name} cell {idx} has exec count"
                ast.parse(cell.source, filename=f"{nb_path.name}#cell{idx}")


def test_generator_check_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_notebooks.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
