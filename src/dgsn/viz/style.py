"""Shared look of the fit figures.

Chain colours are the first four slots of a colour-vision-checked categorical
order, assigned by chain number and never by rank, so chain 3 is the same
colour in every figure.  The two bands keep one colour each throughout.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHAIN = ("#257de0", "#f47230", "#00a888", "#d28e05", "#e24d8b", "#008a17")
BAND = {1: "#008a17", 2: "#c2185b"}          # g, r
BAND_NAME = {1: "g", 2: "r"}
INK = "#222222"
MUTED = "#8a8a8a"
MODE_LO, MODE_HI = "#1b64be", "#d2501c"      # -1 sd, +1 sd


def chain_colour(c: int) -> str:
    return CHAIN[(int(c) - 1) % len(CHAIN)]


def setup():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "lines.linewidth": 1.4, "legend.frameon": False,
        "savefig.bbox": "tight",
    })


def save(fig, out, stem: str, paper: bool = False):
    """PNG always; PDF too for paper candidates."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.png")
    if paper:
        fig.savefig(out / f"{stem}.pdf")
    plt.close(fig)
    print(f"wrote {out / stem}.png" + (" (+pdf)" if paper else ""))
