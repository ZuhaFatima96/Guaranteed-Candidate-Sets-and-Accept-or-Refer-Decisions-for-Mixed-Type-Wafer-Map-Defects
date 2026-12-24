"""The look of every figure in one place, so all figures match. Change a value here, then run the make_fig_*.py
scripts again to remake every figure the same way.

Graphs: Arial text, thin dark axis lines on the left and bottom only, short ticks pointing outwards, legends
without a frame and bold panel letters (a, b). The four series colours are greens, a sea-green and blues, in a fixed
order that passes a colour-blind check (each neighbour pair stays apart under protanopia and deuteranopia): green
marks our method, blue and navy the baselines, sea-green a second variant of ours.
Sizes follow IEEE: one column is 3.5 in wide, two columns 7.16 in, and text is 8 pt."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.transforms import offset_copy  # noqa: E402

ONE_COLUMN = 3.5  # inches (IEEE)
TWO_COLUMNS = 7.16  # inches (IEEE)
FONTS = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]  # IEEE suggests Arial, Helvetica or Times
SIZE = 8  # points, at the printed size

# graph colours (checked for colour-blind safety in this order)
GREEN, BLUE, SEAGREEN, NAVY = "#248D45", "#2C6FBB", "#17A589", "#1F4E9C"
LIGHTBLUE = "#5FA8E8"  # a fifth series only with direct labels (it is light on white)
COLORS = {"final": GREEN, "radius": SEAGREEN, "plain": BLUE, "rdpnet": NAVY,  # one colour per model, in every figure
          "guaranteed": GREEN, "fixed": BLUE,  # our accept rule is green, the usual fixed cut-off blue
          "accept": GREEN, "refer": BLUE}
INK, INK2, GRID = "#1A1A1A", "#5C5C5C", "#E6E6E6"
WAFER = ListedColormap(["#FFFFFF", "#D0E8C7", "#1A6B36"])  # wafer map dies: 0 = no die, 1 = pass, 2 = fail

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "analysis", "out")  # the CSV files the analysis scripts write


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONTS, "font.size": SIZE,
        "axes.labelsize": SIZE, "axes.titlesize": SIZE, "xtick.labelsize": SIZE, "ytick.labelsize": SIZE,
        "legend.fontsize": SIZE, "legend.frameon": False,
        "axes.edgecolor": INK, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK, "ytick.color": INK, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
        "pdf.fonttype": 42, "ps.fonttype": 42,  # fonts embedded as TrueType, as IEEE PDF checks require
        "svg.fonttype": "none",  # text stays text in the SVG, so it can be edited
    })


def panel(ax, letter, title):
    """A bold panel letter (Nature style) and the panel's title next to it, above the top-left corner."""
    ax.text(0, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=SIZE + 1, ha="left", va="bottom")
    shifted = offset_copy(ax.transAxes, fig=ax.figure, x=10, y=0, units="points")
    ax.text(0, 1.04, title, transform=shifted, ha="left", va="bottom")


def y_grid(ax):
    """Light horizontal lines behind the data, to help read values off the y-axis."""
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    """Saves out/name.pdf (for the paper), out/name.svg (editable in Inkscape or Illustrator) and out/name.png."""
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    out = os.path.join(HERE, "out", name)
    face = fig.get_facecolor()
    fig.savefig(out + ".pdf", facecolor=face)
    fig.savefig(out + ".png", dpi=600, facecolor=face)
    fig.savefig(out + ".svg", facecolor=face)  # its text asks for Arial first, then the other fonts in FONTS
    plt.close(fig)
    print("saved", os.path.normpath(out) + ".pdf / .svg / .png")
