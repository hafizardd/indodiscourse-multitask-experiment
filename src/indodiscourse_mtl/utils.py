"""Shared hashing, atomic IO, seeding, runtime metadata, and path helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the lowercase hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_json_atomic(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Atomically write UTF-8 LF JSON to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    text = json.dumps(payload, indent=indent, ensure_ascii=False, default=_json_default) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)
    os.replace(tmp_path, target)
    return target


def read_json(path: str | Path) -> Any:
    """Read UTF-8 JSON from ``path``."""
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def mask_small_count(count: int, threshold: int = 10) -> int | str:
    """Mask small aggregate counts (e.g. ``<10``) for aggregate-only public EDA summaries."""
    if 0 < count < threshold:
        return f"<{threshold}"
    return int(count)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _get_git_commit(repo_root: Path | None) -> str | None:
    if repo_root is None or not (repo_root / ".git").exists():
        return None
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_runtime_environment(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Capture Python, hardware, git commit, and core library versions."""
    packages = (
        "numpy",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "scipy",
        "matplotlib",
        "torch",
        "transformers",
    )
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None

    gpu_info: dict[str, Any] = {"available": False, "device_count": 0, "devices": []}
    try:
        import torch

        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            devices = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
            gpu_info = {"available": True, "device_count": count, "devices": devices}
    except ImportError:
        pass

    root_path = Path(repo_root) if repo_root is not None else None
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "git_commit": _get_git_commit(root_path),
        "gpu": gpu_info,
        "packages": versions,
    }


def find_kaggle_input(
    filename: str,
    search_roots: list[Path] | tuple[Path, ...] | None = None,
) -> list[Path]:
    """Locate files matching ``filename`` under Kaggle input or local output roots."""
    roots = list(search_roots) if search_roots is not None else [Path("/kaggle/input")]
    matches: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            resolved = direct.resolve()
            if resolved not in seen:
                seen.add(resolved)
                matches.append(resolved)
        for found in sorted(root.rglob(filename)):
            if found.is_file():
                resolved = found.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    matches.append(resolved)
    return matches
