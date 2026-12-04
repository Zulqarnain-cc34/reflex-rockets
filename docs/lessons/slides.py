"""Page layout for the lesson PDFs: a 16:9 page, content on the left, a lined notes box on the right."""
import textwrap

import numpy as np

import matplotlib
from matplotlib.patches import FancyBboxPatch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAGE = (13.33, 7.5)                      # inches, 16:9
INK, MUTED, ACCENT, LINE = "#1d2330", "#5c6577", "#d9582b", "#c9ced8"
BLUE, GREEN, RED, ORANGE = "#3c6fd1", "#2f9e5b", "#d0433f", "#e08a22"
CONTENT = (0.04, 0.10, 0.62, 0.72)       # left, bottom, width, height of the content area
NOTES_X = 0.70                           # notes box from here to the right edge

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": LINE, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})


class Lesson:
    """Collects pages; page numbers and the footer are added automatically."""

    def __init__(self, pdf, number, title):
        self.pdf, self.number, self.title, self.page_no = pdf, number, title, 0

    def page(self, heading, subheading="", notes=True):
        self.page_no += 1
        fig = plt.figure(figsize=PAGE, facecolor="white")
        fig.text(0.04, 0.925, heading, fontsize=24, weight="bold")
        if subheading:
            fig.text(0.04, 0.875, subheading, fontsize=13.5, color=MUTED)
        fig.text(0.04, 0.03, f"Reflex Rockets · Lesson {self.number}: {self.title}", fontsize=9, color=MUTED)
        fig.text(0.96, 0.03, str(self.page_no), fontsize=9, color=MUTED, ha="right")
        if notes:
            notes_box(fig)
        return fig

    def save(self, fig):
        self.pdf.savefig(fig)
        plt.close(fig)


def notes_box(fig, top=0.84, bottom=0.08, left=NOTES_X, right=0.96):
    """A rounded box with ruled lines to write on."""
    ax = fig.add_axes([left, bottom, right - left, top - bottom])
    ax.set_axis_off()
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#fafbfc", ec=LINE, lw=1.2))
    ax.text(0.05, 0.955, "Your notes", fontsize=12, weight="bold", color=MUTED, va="top")
    for y in [0.88 - k * 0.058 for k in range(15)]:
        ax.plot([0.05, 0.95], [y, y], color=LINE, lw=0.8)


def text(fig, x, y, body, size=13, width=58, color=INK, **kw):
    """Wrapped paragraph(s); blank lines separate paragraphs. Returns the figure text object."""
    paragraphs = [textwrap.fill(p, width) for p in body.strip().split("\n\n")]
    return fig.text(x, y, "\n\n".join(paragraphs), fontsize=size, color=color, va="top", linespacing=1.45, **kw)


def code(fig, x, y, source, width=0.6, size=11.5):
    """A grey code panel with the source in a monospace font."""
    lines = source.strip("\n").splitlines()
    height = 0.04 + 0.034 * len(lines) * size / 11.5
    ax = fig.add_axes([x, y - height, width, height])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02",
                                fc="#f3f4f7", ec=LINE, transform=ax.transAxes))
    ax.text(0.02, 0.5, "\n".join(lines), family="DejaVu Sans Mono", fontsize=size, va="center",
            transform=ax.transAxes, linespacing=1.5)
    return y - height


def callout(fig, x, y, body, width=0.6, color=ACCENT, size=12.5, wrap=80):
    """A coloured box for a question or a key idea."""
    wrapped = "\n".join(textwrap.fill(p, wrap) for p in body.strip().split("\n"))
    n = wrapped.count("\n") + 1
    height = 0.03 + 0.036 * n * size / 12.5
    ax = fig.add_axes([x, y - height, width, height])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03",
                                fc=color + "14", ec=color, lw=1.4, transform=ax.transAxes))
    ax.text(0.025, 0.5, wrapped, fontsize=size, va="center", transform=ax.transAxes, linespacing=1.45)
    return y - height


def table(fig, rect, rows, header, col_widths, size=11):
    """A simple table: rows are tuples of strings, or (string, colour) pairs."""
    ax = fig.add_axes(rect)
    ax.set_axis_off(), ax.set_xlim(0, 1), ax.set_ylim(0, len(rows) + 1)
    edges = np.concatenate([[0], np.cumsum(col_widths)])
    for k, title in enumerate(header):
        ax.text(edges[k] + 0.01, len(rows) + 0.5, title, fontsize=size, weight="bold", color=MUTED,
                va="center")
    ax.plot([0, 1], [len(rows), len(rows)], color=LINE, lw=1.2)
    for r, row in enumerate(rows):
        y = len(rows) - r - 0.5
        for k, cell in enumerate(row):
            label, colour = cell if isinstance(cell, tuple) else (cell, INK)
            ax.text(edges[k] + 0.01, y, label, fontsize=size, color=colour, va="center",
                    weight="bold" if colour != INK else "normal")
        ax.plot([0, 1], [y - 0.5, y - 0.5], color=LINE, lw=0.6)
    return ax
