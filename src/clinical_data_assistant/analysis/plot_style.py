"""One chart style for every notebook: a muted surface, blue data, orange highlights."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

BLUE: str = "#2a78d6"
ORANGE: str = "#eb6834"
GRAY: str = "#8a8984"
RED: str = "#e34948"
TEXT_SECONDARY: str = "#52514e"
SURFACE: str = "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", [BLUE, "#f0efec", RED])


def apply_style() -> None:
    """Set matplotlib defaults for the project's charts."""
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": "#c3c2b7",
            "axes.labelcolor": TEXT_SECONDARY,
            "text.color": "#0b0b0b",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e5e0",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.titleweight": "bold",
            "axes.titlesize": 11,
            "font.size": 9,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )
