# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Shared figure style: palette, font and export settings."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

REPORTS = Path(__file__).resolve().parents[2] / "reports"
AUTHOR = "Aaditya Kini"
FONT = "Source Sans 3"
PNG_COMPRESSION = 2

INK = "#1F2430"
BLUE = "#1F4E79"
GREY = "#9A928A"
RED = "#A8453B"  # losses and breaches only

# For profit and loss heatmaps; centre the colour scale on zero when using it.
DIVERGING = LinearSegmentedColormap.from_list("loss_gain", [RED, "#FFFFFF", BLUE])


def percent(level):
    """A confidence level as a label: 0.99 gives '99%' and 0.975 gives '97.5%'."""
    return f"{100 * level:g}%"


def use_style():
    """Register the bundled font and apply the project style."""
    # The font ships with the repository so a fresh clone draws the same figures.
    for path in sorted((REPORTS / "fonts").glob("*.ttf")):
        font_manager.fontManager.addfont(path)
    plt.style.use(REPORTS / "style.mplstyle")


def save_figure(fig, name, folder=REPORTS / "figures"):
    """Save a PDF for the report and a 200 dpi PNG for the README."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # Dates are dropped so that rebuilding a figure does not change the file.
    fig.savefig(
        folder / f"{name}.pdf",
        metadata={
            "Author": AUTHOR,
            "Creator": AUTHOR,
            "Producer": None,
            "CreationDate": None,
        },
    )
    fig.savefig(
        folder / f"{name}.png",
        dpi=200,
        metadata={"Author": AUTHOR, "Software": None},
        pil_kwargs={"compress_level": PNG_COMPRESSION},
    )
