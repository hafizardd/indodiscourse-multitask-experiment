"""Shared academic matplotlib styling and figure export utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Colorblind-safe Okabe-Ito-inspired palette for consistent thesis visuals.
PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "navy": "#1F3B5C",
    "gray": "#6C757D",
    "light_gray": "#E9ECEF",
}

CONDITION_COLORS = {
    "stl_toxicity": PALETTE["gray"],
    "stl_polarization": PALETTE["gray"],
    "mtl_lambda_03": PALETTE["sky"],
    "mtl_lambda_05": PALETTE["blue"],
    "mtl_lambda_07": PALETTE["teal"],
    "mtl_selected": PALETTE["vermilion"],
}


def apply_plot_style() -> None:
    """Apply clean, readable styling suitable for notebooks and thesis figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#495057",
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "font.family": "DejaVu Sans",
        }
    )


def save_figure(fig: Figure, path: str | Path, dpi: int = 200) -> Path:
    """Save figure tightly and return resolved path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=dpi, bbox_inches="tight", facecolor="white")
    return target.resolve()
