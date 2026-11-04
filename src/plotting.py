"""Shared matplotlib style so every figure in the report looks consistent:
thin marks, recessive grid, no top/right spines, text in neutral ink."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # render to files, no window needed
import matplotlib.pyplot as plt

from . import config


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "figure.facecolor": config.SURFACE,
        "axes.facecolor": config.SURFACE,
        "savefig.facecolor": config.SURFACE,
        "axes.edgecolor": config.GRID_COLOR,
        "axes.labelcolor": config.MUTED_COLOR,
        "axes.titlecolor": config.TEXT_COLOR,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": config.GRID_COLOR,
        "grid.linewidth": 0.8,
        "xtick.color": config.MUTED_COLOR,
        "ytick.color": config.MUTED_COLOR,
        "text.color": config.TEXT_COLOR,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "font.size": 10,
    })


def save(fig, name: str) -> None:
    path = config.FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(config.ROOT)}")


setup_style()
