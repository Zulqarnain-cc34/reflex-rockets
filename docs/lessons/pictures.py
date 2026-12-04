"""Drawing helpers shared by the lessons: the world, the rocket picture, flight paths, boxes and arrows."""
import functools
import math

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

from slides import INK, LINE, MUTED, PAGE, RED

from reflex_rockets.config import (HEIGHT, MAX_THRUST, ROCKET_SIZE, TARGET, TARGET_RADIUS, THRUSTER_X,
                                   WIDTH)
from reflex_rockets.render import ASSETS

SPRITE_FLAME_ROW = 385      # rows below this in rocket.png are the drawn flame; we draw real flames instead


def square_rect(left, bottom, width):
    """[left, bottom, width, height] of a square area on the page (pages are wider than tall)."""
    return [left, bottom, width, width * PAGE[0] / PAGE[1]]


def world_axes(fig, rect, cfg, title=None, title_size=12, view=None):
    """An axes showing the world of cfg (walls, obstacles, target), 1 px = 1 unit.

    view: (centre_x, centre_y, half_width) to zoom in on a square part of the world
          (use square_rect for rect); None shows the whole world.
    """
    ax = fig.add_axes(rect, facecolor="#f7f8fa")
    for ox, oy, w, h in cfg.obstacles:
        ax.add_patch(Rectangle((ox, oy), w, h, color="#8b90a0"))
    ax.add_patch(Circle(TARGET, TARGET_RADIUS, fill=False, ec=RED, lw=1.5))
    if view is None:
        ax.set_xlim(0, WIDTH), ax.set_ylim(0, HEIGHT)
    else:
        cx, cy, half = view
        ax.add_patch(Rectangle((0, 0), WIDTH, HEIGHT, fill=False, ec=INK, lw=3))   # the screen edges
        ax.set_facecolor("#e4e6eb")
        ax.add_patch(Rectangle((0, 0), WIDTH, HEIGHT, color="#f7f8fa", zorder=0))
        ax.set_xlim(cx - half, cx + half), ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True), side.set_color(LINE)
    if title:
        ax.set_title(title, fontsize=title_size, loc="left", color=MUTED)
    return ax


def draw_path(ax, path, colour, crashed, lw=2):
    """A flight path: a dot at the start, a dot (or a cross for a crash) at the end."""
    ax.plot(path[:, 0], path[:, 1], color=colour, lw=lw)
    ax.plot(*path[0], "o", color=colour, ms=7)
    ax.plot(*path[-1], "X" if crashed else "o", color=colour, ms=10 if crashed else 6, mec="white")


def box(ax, xy, w, h, label, colour, size=12.5):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                                fc=colour + "22", ec=colour, lw=1.8))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, label, ha="center", va="center", fontsize=size, weight="bold")


def arrow(ax, start, end, colour=INK, curve=0.0, lw=1.8):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, lw=lw, color=colour,
                                 connectionstyle=f"arc3,rad={curve}"))


# ---------------------------------------------------------------- the rocket picture
@functools.lru_cache(maxsize=1)
def _sprite():
    """The game's rocket picture (rocket.png, nose up) without its drawn flame."""
    pixels = np.array(Image.open(ASSETS / "rocket.png").convert("RGBA"))
    pixels[SPRITE_FLAME_ROW:, :, 3] = 0
    return Image.fromarray(pixels)


def draw_rocket(ax, x, y, theta, scale=1.0, thrusts=None, alpha=1.0, zorder=6):
    """The rocket picture at (x, y), turned by theta (0 = nose up, + = left), as in the game window.

    scale:   1 = true size (ROCKET_SIZE px); bigger to be seen on a whole-world picture
    thrusts: the 4 thrusts of this frame, drawn as flames under T1..T4 (longer = harder push)
    """
    size = ROCKET_SIZE * scale
    image = _sprite().rotate(math.degrees(theta), resample=Image.BICUBIC, expand=True)
    half = size / 2 * image.size[0] / _sprite().size[0]
    limits = ax.get_xlim(), ax.get_ylim()
    ax.imshow(np.asarray(image), extent=(x - half, x + half, y - half, y + half), alpha=alpha, zorder=zorder,
              interpolation="bilinear")
    ax.set_xlim(limits[0]), ax.set_ylim(limits[1])          # imshow would zoom to the picture
    if thrusts is None:
        return
    c, s = math.cos(theta), math.sin(theta)
    turn = lambda px, py: (x + px * c - py * s, y + px * s + py * c)
    nozzle_y, width = -0.25 * size, 0.05 * size
    for offset, thrust in zip(THRUSTER_X, thrusts):
        length = 0.5 * size * thrust / MAX_THRUST
        if length < 0.02 * size:
            continue
        px = offset / max(THRUSTER_X) * 0.15 * size
        flame = [turn(px - width, nozzle_y), turn(px + width, nozzle_y), turn(px, nozzle_y - length)]
        ax.add_patch(Polygon(flame, closed=True, fc="#ffb02e", ec="#e8590c", lw=0.8, alpha=alpha,
                             zorder=zorder - 1))


def page_arrow(fig, ax, data_point, page_point, colour=INK):
    """An arrow on the page, from a point in ax's data to a point on the page (0..1 coordinates)."""
    start = fig.transFigure.inverted().transform(ax.transData.transform(data_point))
    fig.patches.append(FancyArrowPatch(start, page_point, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=18, lw=2, color=colour))
