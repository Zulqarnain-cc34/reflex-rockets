"""Lesson 2, first part: the weak points of a flight plan, with a picture page for each one.

Every rocket here is the Lesson 1 rocket (flights.find_hitting_plan), flown by the project's own
physics. Only the gust needs the checked copy of the physics in closed_loop_preview.py, because
the real engine has no way to push a rocket in the middle of a flight.
"""
import math
import time
from pathlib import Path
from dataclasses import dataclass

import numpy as np
from matplotlib.patches import Rectangle

from closed_loop_preview import fly_with_rule, hover_rule, replay
from pictures import arrow, box, draw_path, draw_rocket, page_arrow, square_rect, world_axes
from slides import ACCENT, BLUE, GREEN, INK, MUTED, ORANGE, PAGE, RED, callout, table, text

from reflex_rockets import make_config
from reflex_rockets.config import (CRASHED, FLYING, HIT, MAX_THRUST, N_FRAMES, ROCKET_SIZE, START, TARGET,
                                   TARGET_RADIUS, WIDTH)
from reflex_rockets.physics import fly

CFG = make_config()
HOVER_GOAL = (600.0, 250.0)
GUST = (500, 0.0, -0.1)          # (frame, push added to vx, push added to vy): a gust pushes the rocket down
JITTER_FRAMES = range(600, 606)  # six frames in a row, for the flickering flames
EXTRA_GENERATIONS = 200         # the audit's "later" rocket: the best one this many generations after the first hit
RANDOM_PAD_GENERATIONS = 1000   # weak point 1: GA run with a new random launch pad every generation
MULTI_PADS = tuple(np.linspace(150, 1050, 9))   # weak point 1: one plan evolved for all these pads at once
SMOOTHING_FRAMES = 9             # weak point 7: average the plan over this many frames
CUT_COLUMN = 317                # weak point 4: the frame whose 4 thrusts are set to zero
WORLD_SCALE = 2.2                # rockets drawn this many times true size on whole-world pictures
NEW_WORLDS = [("wall 50 px lower", dict(obstacles=[(450.0, 340.0, 300.0, 20.0)])),
              ("wall 80 px longer", dict(obstacles=[(370.0, 390.0, 380.0, 20.0)])),
              ("gravity 5% stronger", dict(gravity=CFG.gravity * 1.05)),
              ("air drag doubled", dict(drag=CFG.drag * 2))]


# ---------------------------------------------------------------- flights
@dataclass
class Flight:
    """One rocket's flight, up to the frame it stopped."""
    path: np.ndarray        # (frames, 2)
    angles: np.ndarray      # (frames,)
    thrusts: np.ndarray     # (frames, 4) thrusts it used
    status: int             # FLYING (time ran out), HIT or CRASHED
    closest: float          # closest distance to the target (px)

    @property
    def end(self):
        return self.path[-1]

    def result(self):
        """'hits ...', 'crashes' or 'misses by ... px'."""
        if self.status == HIT:
            return f"hits (closest {self.closest:.1f} px; a hit is under {TARGET_RADIUS:.0f})"
        if self.status == CRASHED:
            return "crashes"
        return f"misses by {self.closest - TARGET_RADIUS:.0f} px"


def fly_plan(plan, cfg=CFG, start=START):
    """The plan flown by the real engine."""
    result = fly(plan[None], cfg, start=start, record=True)
    end = int(result.end_frame[0]) + 1
    return Flight(result.path[0, :end], result.angles[0, :end], plan[:end], int(result.status[0]),
                  float(result.closest[0]))


def fly_with_gust(rule):
    """A rule (or a replayed plan) flown with GUST; the checked copy of the physics, which has no target."""
    log = []
    path, angles, status = fly_with_rule(rule, CFG, START, kick=GUST, thrust_log=log)
    closest = float(np.hypot(path[:, 0] - TARGET[0], path[:, 1] - TARGET[1]).min())
    return Flight(path, angles, np.array(log), status, closest)


def same_situation(flight, min_gap=100):
    """Two frames, far apart in time, where the rocket is in almost the same state (angle, spin, speed)
    but the plan's thrust differs the most. Returns (frame_a, frame_b)."""
    angle, speed = flight.angles, np.vstack([[0.0, 0.0], np.diff(flight.path, axis=0)])
    spin = np.concatenate([[0.0], np.diff(angle)])
    total, turn = flight.thrusts.sum(1), flight.thrusts[:, :2].sum(1) - flight.thrusts[:, 2:].sum(1)
    best, pair = -1.0, None
    for a in range(20, len(angle) - min_gap):
        b = np.arange(a + min_gap, len(angle))
        alike = ((np.abs(angle[b] - angle[a]) < 0.03) & (np.abs(spin[b] - spin[a]) < 0.0005)
                 & (np.abs(speed[b] - speed[a]).max(1) < 0.15))
        if alike.any():
            difference = np.abs(total[b] - total[a]) + np.abs(turn[b] - turn[a])
            k = np.argmax(np.where(alike, difference, -1.0))
            if difference[k] > best:
                best, pair = difference[k], (a, int(b[k]))
    return pair


def smoothed(plan, frames=SMOOTHING_FRAMES):
    """The plan with each thruster averaged over `frames` frames: same pushes, without the flicker."""
    pad = frames // 2
    kernel = np.ones(frames) / frames
    return np.column_stack([np.convolve(np.pad(plan[:, k], pad, mode="edge"), kernel, mode="valid")
                            for k in range(plan.shape[1])])


def cut(plan, column=CUT_COLUMN):
    """The plan with all 4 thrusters off on one frame."""
    out = plan.copy()
    out[column] = 0.0
    return out


def jitter(thrusts):
    """How much the thrust changes from one frame to the next, on average."""
    return float(np.abs(np.diff(thrusts, axis=0)).mean())


def wall_clearance(flight, cfg=CFG):
    """Smallest gap (px) between the rocket's box and the first obstacle during the flight, and its frame."""
    ox, oy, w, h = cfg.obstacles[0]
    half = ROCKET_SIZE / 2
    x, y = flight.path[:, 0], flight.path[:, 1]
    gap_x = np.maximum(np.maximum(ox - (x + half), (x - half) - (ox + w)), 0)
    gap_y = np.maximum(np.maximum(oy - (y + half), (y - half) - (oy + h)), 0)
    gap = np.hypot(gap_x, gap_y)
    return float(gap.min()), int(gap.argmin())


def state_at(flight, frame):
    """Angle (deg), spin (rad/frame) and speed (vx, vy) at a frame."""
    vx, vy = flight.path[frame] - flight.path[frame - 1]
    return np.degrees(flight.angles[frame]), flight.angles[frame] - flight.angles[frame - 1], vx, vy


# ---------------------------------------------------------------- drawing helpers
def rockets_along(ax, flight, frames, scale=WORLD_SCALE, alpha=1.0):
    """The rocket picture at some frames of a flight (frames past its end are skipped)."""
    for f in frames:
        if f < len(flight.path):
            draw_rocket(ax, *flight.path[f], flight.angles[f], scale=scale, alpha=alpha)


def snapshot(fig, left, bottom, width, centre, half, title):
    """A zoomed-in square view of the world around centre."""
    ax = world_axes(fig, square_rect(left, bottom, width), CFG, view=(*centre, half))
    ax.set_title(title, fontsize=10, loc="left", color=MUTED)
    return ax


def thrust_bars(fig, rect, thrusts, colour):
    ax = fig.add_axes(rect)
    ax.bar(["T1", "T2", "T3", "T4"], thrusts, color=colour)
    ax.set_ylim(0, MAX_THRUST), ax.set_ylabel("thrust", fontsize=9), ax.tick_params(labelsize=9)
    return ax


# ---------------------------------------------------------------- pages
def page_overview(lesson, plan, flights):
    fig = lesson.page("Your approach today: the flight plan",
                      "Its strengths and weak points, shown on the Lesson 1 rocket and checked on 40 rockets")
    y = callout(fig, 0.04, 0.83, f"What it does well: very simple; the physics engine flies about "
                f"{round(flights['flights_per_second'], -3):,.0f} flights a second on this laptop; and a plan can "
                "describe any flight the physics allows.", width=0.62, color=GREEN, wrap=88, size=11)
    audit = flights["audit"]["all"]
    a, b = flights["same_situation"]
    rows = [("1  Tied to one launch pad", f"300 px left or right it never hits ({audit['pads_never_hit']} of "
             f"{audit['n']} rockets)"),
            ("2  Can't react", f"a small gust: the plan {flights['gust_plan'].result()} "
             f"({audit['gust_missed'][-GUST[2]]} of {audit['n']} rockets miss)"),
            ("3  Fragile", f"can't correct a small error: {audit['tilt_loss_median']:.1f}° of tilt loses a typical hit"),
            ("4  Huge genome", f"{plan.size:,} numbers, each used on one frame only"),
            ("5  Nothing carries over", f"frames {a} and {b}: almost the same tilt and spin; thrust "
             f"{plan[a].sum():.3f} vs {plan[b].sum():.3f}"),
            ("6  Jittery thrust", f"each thruster jumps {jitter(plan):.3f} per frame; smoothed, the path "
             f"moves only {flights['smooth_shift']:.1f} px"),
            ("7  A new world breaks it", "move the wall or change gravity a little: the plan fails"),
            ("8  Only the GA learns", "the thrusts are a fixed plan; all learning happens between flights")]
    table(fig, [0.04, 0.135, 0.62, y - 0.17], rows, ["weak point", "evidence from your project"],
          [0.30, 0.70], size=10)
    text(fig, 0.04, 0.11, f"The next pages show each one in pictures. \"40 rockets\" = the first hit and a "
         f"rocket {EXTRA_GENERATIONS} generations later, from each of 20 GA runs.", size=10, color=MUTED, width=110)
    lesson.save(fig)


def page_tied_to_pad(lesson, flights):
    fig = lesson.page("Weak point 1: tied to one launch pad",
                      "The same flight plan from three pads: the same path, slid sideways")
    ax = world_axes(fig, [0.04, 0.33, 0.45, 0.51], CFG)
    colours = [BLUE, GREEN, ORANGE]
    for flight, colour in zip(flights["pads"], colours):
        draw_path(ax, flight.path, colour, flight.status == CRASHED, lw=1.6)
        rockets_along(ax, flight, [0, 350, 700, 1050, len(flight.path) - 1])
    middle, right = flights["pads"][1].path, flights["pads"][2].path
    for f in (350, 700):
        arrow(ax, middle[f] + (25, 0), right[f] - (25, 0), colour=INK, lw=1.4)
        ax.text(*(middle[f] + right[f]) / 2 + (0, 18), "+300 px", ha="center", fontsize=9)
    for k, (label, flight, colour) in enumerate(zip(["pad x = 300", "pad x = 600 (evolved here)",
                                                     "pad x = 900"], flights["pads"], colours)):
        fig.text(0.51, 0.80 - k * 0.08, "●  " + label, color=colour, fontsize=10.5, weight="bold")
        fig.text(0.525, 0.80 - k * 0.08 - 0.03, flight.result().split(" (")[0], fontsize=10)
    audit = flights["audit"]["all"]
    text(fig, 0.51, 0.55, "Nothing in the physics depends on where the rocket is, so every push moves it "
         "the same way wherever it is. The path keeps its shape and slides exactly 300 px. The wall and the "
         f"target don't slide with it.\n\nChecked on {audit['n']} rockets: the path always slides exactly, "
         "and none hits from 300 px away.", size=10, width=32)
    pads = flights["random_pads"]
    random, fixed = pads[True]["hit_rates"], pads[False]["hit_rates"]
    multi = flights["multi_pad"]
    callout(fig, 0.04, 0.27, "Can't evolution learn this? With a new random pad every generation, only "
            f"{min(random):.1%}-{max(random):.1%} of rockets hit in the last 100 of {RANDOM_PAD_GENERATIONS} "
            f"generations ({len(random)} GA runs; same pad every time: {min(fixed):.0%}-{max(fixed):.0%}). "
            f"Evolved for {len(MULTI_PADS)} fixed pads at once, the best plan we found hits from {len(multi)} of "
            f"them (pads at x = {min(multi):.0f} to {max(multi):.0f}), passing the target at a different frame "
            "from each. "
            "It learns a list for the pads it was given; it never notices where it is.",
            width=0.62, wrap=92, size=10.5)
    lesson.save(fig)


def page_cant_react(lesson, flights):
    fig = lesson.page("Weak point 2: it can't react",
                      f"At frame {GUST[0]} a gust pushes the rocket down. Who notices?")
    frames = [GUST[0] - 5, GUST[0] + 20, 800, 1290]
    rows = [("flight plan", flights["gust_plan"], flights["pads"][1], TARGET, ACCENT),
            ("feedback rule", flights["gust_rule"], flights["calm_rule"], HOVER_GOAL, GREEN)]
    for r, (label, gusty, calm, goal, colour) in enumerate(rows):
        bottom = 0.53 - r * 0.32
        fig.text(0.04, bottom + 0.29, label, fontsize=12, weight="bold", color=colour)
        for k, f in enumerate(frames):
            centre = np.clip(gusty.path[min(f, len(gusty.path) - 1)], 260, [WIDTH - 260, 540])
            ax = snapshot(fig, 0.04 + k * 0.158, bottom, 0.13, centre, 260, f"frame {f}")
            ax.plot(*goal, "+", color=RED, ms=12, mew=2)
            ax.plot(*calm.path[:f].T, ls="--", color=MUTED, lw=1)
            ax.plot(*gusty.path[:f].T, color=colour, lw=1.6)
            if k > 0:
                rockets_along(ax, calm, [f], scale=2.2, alpha=0.3)
            rockets_along(ax, gusty, [f], scale=2.2)
            if k == 1:
                x, y = gusty.path[f]
                arrow(ax, (x + 70, y + 140), (x + 70, y + 30), colour=BLUE, lw=2.5)
                ax.text(x + 85, y + 110, "gust", color=BLUE, fontsize=10, weight="bold")
    audit = flights["audit"]["all"]
    text(fig, 0.04, 0.17, f"Gust: {-GUST[2]} px/frame downward. Faded rocket and dashed line = the same flight "
         f"without it. The plan keeps doing its list and stays pushed down: it {flights['gust_plan'].result()} "
         f"(all {audit['gust_missed'][-GUST[2]]} rockets tested miss, and all {audit['gust_all_directions_missed']} "
         f"miss with the gust from any of 4 directions; the smallest gust that breaks a hit is a median "
         f"{audit['smallest_gust_median']:.3f}). The hand-written rule reads where it is every frame and climbs "
         "back to its goal (+).", size=10, width=100)
    lesson.save(fig)


def page_fragile(lesson, flights):
    base, tilted = flights["pads"][1], flights["tilt_19"]
    gap, gap_frame = wall_clearance(base)
    fig = lesson.page("Weak point 3: fragile",
                      f"A fixed plan can't correct a small error, and its path clears the wall by only {gap:.1f} px")
    crash = len(tilted.path) - 1
    corner = np.array(CFG.obstacles[0][:2])

    # the whole flight: one shot that just grazes the corner, and the same shot aimed 1° off
    world = world_axes(fig, [0.04, 0.29, 0.38, 0.38 * PAGE[0] / PAGE[1] / 1.5], CFG,
                       title="the whole flight", title_size=10)
    draw_path(world, base.path, GREEN, crashed=False, lw=1.8)
    draw_path(world, tilted.path, ORANGE, crashed=True, lw=1.8)
    centre = (corner + base.path[gap_frame] + tilted.path[crash]) / 3
    half = 34
    world.add_patch(Rectangle(centre - half, 2 * half, 2 * half, fill=False, ec=INK, lw=1.2, ls="--"))

    # the same moment, magnified: the green rocket slips past, the orange one hits the corner
    zoom = snapshot(fig, 0.47, 0.33, 0.19, centre, half, "zoomed in at the wall's corner")
    zoom.plot(*base.path[gap_frame - 60:gap_frame + 25].T, color=GREEN, lw=1.6)
    zoom.plot(*tilted.path[crash - 60:].T, color=ORANGE, lw=1.6)
    for flight, frame, colour, z in [(tilted, crash, ORANGE, 6), (base, gap_frame, GREEN, 7)]:
        draw_rocket(zoom, *flight.path[frame], flight.angles[frame], alpha=0.85, zorder=z)
        zoom.add_patch(Rectangle(flight.path[frame] - ROCKET_SIZE / 2, ROCKET_SIZE, ROCKET_SIZE, fill=False,
                                 ls="--", ec=colour, lw=1.4, zorder=z + 2))
    green_box_top_right = base.path[gap_frame] + ROCKET_SIZE / 2
    zoom.plot(*zip(green_box_top_right, corner), color=RED, lw=2.4, zorder=10)
    zoom.annotate(f"{gap:.1f} px", corner, xytext=corner + (-30, 9), fontsize=11, weight="bold", color=RED,
                  arrowprops=dict(arrowstyle="-", color=RED, lw=1))
    page_arrow(fig, world, centre + (half, -half), (0.465, 0.42))

    fig.text(0.04, 0.245, "●  launched at 20°, as evolved: hits the target", color=GREEN, fontsize=10.5,
             weight="bold")
    fig.text(0.36, 0.245, f"●  launched at 19°: {tilted.result()} at the corner", color=ORANGE,
             fontsize=10.5, weight="bold")
    every = flights["audit"]["all"]
    callout(fig, 0.04, 0.2, f"A fixed plan never checks where the rocket is, so it can't correct a small error. With almost "
            f"no room to spare, a change too small to notice ({every['tilt_loss_median']:.1f}° of tilt, or "
            f"{every['shift_loss_median']:.0f} px at the start, in a typical rocket) loses the hit.",
            width=0.62, wrap=88, size=12)
    lesson.save(fig)


def page_huge_genome(lesson, plan, flights):
    frame = CUT_COLUMN
    flight = flights["pads"][1]
    fig = lesson.page("Weak point 4: a huge genome",
                      f"To the GA, the plan is {plan.size:,} dials: one for each thruster on each frame")
    heat = fig.add_axes([0.08, 0.68, 0.58, 0.12])
    heat.imshow(plan.T, aspect="auto", cmap="Oranges", vmin=0, vmax=MAX_THRUST, interpolation="nearest")
    heat.set_yticks(range(4)), heat.set_yticklabels(["T1", "T2", "T3", "T4"], fontsize=9)
    heat.axvspan(frame - 5, frame + 5, fc="none", ec=BLUE, lw=2)
    heat.set_title(f"the plan: {N_FRAMES} frames × 4 thrusters = {plan.size:,} dials (darker = harder push); "
                   "all random at generation 0", fontsize=10.5, loc="left", color=MUTED)
    heat.set_xlabel("frame", fontsize=9), heat.tick_params(labelsize=9)

    position, theta = flight.path[frame], flight.angles[frame]
    for k, (angle, title) in enumerate([(theta, f"1. frame {frame}: its 4 dials fire"),
                                        (-theta, "2. same 4 dials, tilted the other way")]):
        ax = snapshot(fig, 0.08 + k * 0.30, 0.25, 0.20, position, 30, title)
        draw_rocket(ax, *position, angle, thrusts=plan[frame])
        push = np.array([-math.sin(angle), math.cos(angle)])
        arrow(ax, position + 6 * push, position + 26 * push, colour=BLUE, lw=2.5)
        ax.text(*position + 27 * push + (2, -2), "push", color=BLUE, fontsize=9, weight="bold")
    page_arrow(fig, heat, (frame, 3.6), (0.18, 0.62), BLUE)

    callout(fig, 0.04, 0.17, f"Each dial is one thrust on one frame, and its push depends on the dials before "
            f"it: {plan.size:,} tangled dials make a huge search for the GA.", width=0.62, wrap=96, size=12)
    lesson.save(fig)


def page_no_carry_over(lesson, plan, flights):
    a, b = flights["same_situation"]
    flight = flights["pads"][1]
    fig = lesson.page("Weak point 5: nothing carries over",
                      f"Frames {a} and {b}: almost the same tilt and spin, close in place")
    for k, (frame, colour) in enumerate([(a, BLUE), (b, ORANGE)]):
        left = 0.04 + k * 0.32
        ax = snapshot(fig, left, 0.42, 0.16, flight.path[frame], 40, f"frame {frame} (true size)")
        ax.plot(*flight.path[:frame + 1].T, color=GREEN, lw=1.2)
        draw_rocket(ax, *flight.path[frame], flight.angles[frame], thrusts=plan[frame])
        angle, spin, vx, vy = state_at(flight, frame)
        fig.text(left + 0.17, 0.80, f"tilt      {angle:+.1f}°\nspin     {spin:+.5f}\nspeed x {vx:+.2f}\n"
                 f"speed y {vy:+.2f}", fontsize=10, va="top", linespacing=1.5, family="DejaVu Sans Mono")
        bars = thrust_bars(fig, [left + 0.185, 0.45, 0.10, 0.17], plan[frame], colour)
        bars.set_title(f"total {plan[frame].sum():.3f}", fontsize=10, loc="left", color=colour)
    fig.text(0.04, 0.38, "Two moments from one flight: the look-alike pair with the most different thrust "
             "(found by searching the flight).", fontsize=9.5, color=MUTED)
    callout(fig, 0.04, 0.30, "A plan never reuses what it learned: when the same situation comes back later "
            "in the flight, it can answer completely differently, because every moment is learned on its own.",
            width=0.62, wrap=80, size=13)
    lesson.save(fig)


def page_jittery(lesson, plan, flights):
    flight = flights["pads"][1]
    fig = lesson.page("Weak point 6: jittery thrust",
                      f"Six frames in a row ({JITTER_FRAMES[0]}–{JITTER_FRAMES[-1]}): watch the flames")
    for k, frame in enumerate(JITTER_FRAMES):
        ax = snapshot(fig, 0.04 + k * 0.105, 0.58, 0.095, flight.path[frame], 28, f"frame {frame}")
        draw_rocket(ax, *flight.path[frame], flight.angles[frame], thrusts=plan[frame])
    rule = flights["calm_rule"]
    chart = fig.add_axes([0.08, 0.27, 0.56, 0.23])
    frames = np.arange(300, 901)
    chart.plot(frames, plan[frames].sum(1), color=ACCENT, lw=0.8, label="flight plan")
    chart.plot(frames, rule.thrusts[frames].sum(1), color=GREEN, lw=2, label="feedback rule")
    chart.set_xlabel("frame", fontsize=10), chart.set_ylabel("total thrust", fontsize=10)
    chart.legend(frameon=False, fontsize=10, loc="upper right")
    chart.plot(frames, smoothed(plan)[frames].sum(1), color=INK, lw=1.4, label="plan, smoothed")
    chart.legend(frameon=False, fontsize=10, loc="upper right", ncol=3)
    text(fig, 0.04, 0.185, f"Each thruster of the plan jumps {jitter(plan):.3f} per frame on average (the rule's: "
         f"{jitter(rule.thrusts):.4f}). "
         f"Average the plan over {SMOOTHING_FRAMES} frames (black): the same fuel (to "
         f"{100 * flights['audit']['all']['smooth_fuel_change_max']:.2f}%), and the path moves at most "
         f"{flights['smooth_shift']:.1f} px (in {flights['audit']['all']['n']} rockets: median "
         f"{flights['audit']['all']['smooth_median']:.1f}, at most {flights['audit']['all']['smooth_max']:.1f} px). "
         "The flight's shape comes from the slow trend; the flicker mostly cancels out. (A few px can still "
         f"lose a hit: smoothed, this rocket {flights['smoothed'].result()}, see weak point 3.)", size=10,
         width=100)
    lesson.save(fig)


def page_new_world(lesson, plan, flights):
    fig = lesson.page("Weak point 7: a new world breaks the plan",
                      "The same plan in four slightly different worlds")
    width = 0.30
    for k, ((label, changes), flight) in enumerate(zip(NEW_WORLDS, flights["new_worlds"])):
        row, col = divmod(k, 2)
        cfg = make_config(**changes)
        ax = world_axes(fig, [0.04 + col * (width + 0.02), 0.53 - row * 0.31, width, 0.25], cfg)
        draw_path(ax, flights["pads"][1].path, MUTED, False, lw=1)
        draw_path(ax, flight.path, ACCENT, flight.status == CRASHED, lw=1.6)
        draw_rocket(ax, *flight.end, flight.angles[-1], scale=WORLD_SCALE)
        ax.set_title(f"{label}: {flight.result()}", fontsize=10.5, loc="left", weight="bold",
                     color=RED if flight.status == CRASHED else ORANGE)
    failed = flights["audit"]["all"]["world_failed"]
    n = flights["audit"]["all"]["n"]
    population = flights["audit"]["population_hits"]
    still = [name for name, p in population.items() if p["runs_with_a_hit"] == p["runs"]]
    text(fig, 0.04, 0.19, "Grey = the evolved path in the normal world. The plan can't adjust itself. Of "
         f"{n} rockets, these worlds broke: " + ", ".join(f"{name} {failed[name]}" for name, _ in NEW_WORLDS)
         + ". Evolution does better than one plan: its population is varied, and in " + " / ".join(still)
         + f" some of it still hit in every run ({population[still[0]]['runs']} runs), so the GA recovers by "
         "picking another plan. Adapting is the GA's job, between flights; the plan itself never adapts.",
         size=10, width=100)
    lesson.save(fig)


def page_why_it_improves(lesson, flights):
    pads = flights["random_pads"]
    gens, paths = flights["improving"]
    fig = lesson.page("How your GA learns",
                      "The plan never adapts. The GA does: between flights, by choosing")
    colours = [MUTED, BLUE, ORANGE, GREEN]
    for k, (g, flight, colour) in enumerate(zip(gens, paths, colours)):
        ax = world_axes(fig, [0.04 + k * 0.158, 0.55, 0.145, 0.24], CFG)
        draw_path(ax, flight.path, colour, flight.status == CRASHED, lw=1.4)
        ax.set_title(f"gen {g}: {flight.result().split(' (')[0]}", fontsize=9.5, loc="left", color=colour,
                     weight="bold")
    fig.text(0.04, 0.81, "the best plan of a generation (GA run 1, same pad every time)", fontsize=10, color=MUTED)

    chart = fig.add_axes([0.08, 0.30, 0.56, 0.18])
    for random_start, colour, label in ((False, GREEN, "same pad every generation"),
                                        (True, RED, "new random pad every generation")):
        curve = np.convolve(pads[random_start]["curve"], np.ones(20) / 20, mode="valid")
        chart.plot(np.arange(len(curve)) + 10, curve, color=colour, lw=1.8, label=label)
    chart.set_ylabel("share of rockets\nthat hit", fontsize=10), chart.set_xlabel("generation", fontsize=10)
    chart.legend(frameon=False, fontsize=10, loc="center right")
    chart.set_title("averaged over 20 generations", fontsize=9, loc="left", color=MUTED)
    text(fig, 0.04, 0.205, f"Each generation the GA keeps the {CFG.n_elites} best plans and makes children by mixing "
         "and changing well-scored plans (with a bonus for new routes). Better lists survive, so the next "
         "generation scores higher. Nothing inside a flight "
         "reacts: the learning is the GA choosing lists. And it can only learn what stays the same. With one "
         "pad, a list that hits keeps hitting, so it is kept and improved; with a new random pad each time, "
         "no list keeps working, and the hits stay near zero.", size=10, width=100)
    lesson.save(fig)


def page_only_ga_learns(lesson, flights):
    gens, paths = flights["improving"]
    fig = lesson.page("Weak point 8: only the GA learns, the rocket never does",
                      "The root of most of the others: the thrusts are a fixed plan, decided before the flight")
    loop = fig.add_axes([0.04, 0.49, 0.30, 0.34]); loop.set_xlim(-0.1, 1.08), loop.set_ylim(0, 1), loop.axis("off")
    steps = [((0.30, 0.80), "fly", MUTED), ((0.70, 0.55), "score", ORANGE), ((0.30, 0.30), "choose", GREEN),
             ((-0.05, 0.55), "mix &\nchange", BLUE)]
    for (x, y), label, colour in steps:
        box(loop, (x, y), 0.34, 0.16, label, colour, size=10.5)
    centres = [(x + 0.17, y + 0.08) for (x, y), _, _ in steps]
    for k in range(4):
        a, b = np.array(centres[k]), np.array(centres[(k + 1) % 4])
        arrow(loop, a + 0.28 * (b - a), b - 0.28 * (b - a), curve=-0.2)
    loop.text(0.5, 0.12, "between flights, once per generation", ha="center", fontsize=9.5, color=MUTED)
    fig.text(0.04, 0.84, "the GA: where all the learning happens", fontsize=10.5, weight="bold", color=INK)
    text(fig, 0.36, 0.83, "Mix & change is random. Choosing is biased: each parent wins a contest of "
         f"{CFG.tournament_size} random rockets, judged by score plus half as much novelty (a route unlike the "
         "others). A miss scores closeness × a crash penalty, so closer rockets, and new routes, have more "
         "children; children copy most of their parents' list. A good route "
         f"is built in small steps (run 1: gen {gens[0]} {paths[0].result().split(' (')[0]}, gen {gens[2]} "
         f"{paths[2].result().split(' (')[0]}, gen {gens[3]} hits).\n\nIn the rocket: thrusts = plan[frame]. "
         "The plan is fixed before take-off; the frame number only picks its row. Position, speed and tilt are never read. \"The wall is up there\" is "
         "stored nowhere: rockets that hit it just had fewer children.", size=9.5, width=42)
    rows = [("1  tied to one pad", "fixed plan: it never reads the pad"),
            ("2  can't react", "fixed plan: it never feels the gust"),
            ("3  fragile", "fixed plan: errors are never corrected; and the score never rewards room to spare"),
            ("4  huge genome", "one row per frame: 1300 × 4 (a fixed plan could use far fewer numbers)"),
            ("5  nothing carries over", "fixed plan, one row per frame: frames are linked by time, never by situation"),
            ("6  jittery thrust", "one row per frame, each mutated at random: nothing smooths them"),
            ("7  new world breaks it", "fixed plan: the world is baked into the numbers, never checked")]
    table(fig, [0.04, 0.17, 0.62, 0.25], rows, ["weak point", "cause"],
          [0.26, 0.74], size=9)
    callout(fig, 0.04, 0.155, "A controller evolved by the GA still learns only between flights, but it reacts "
            "in every frame to what it senses: thrusts = rule(x, y, speed, tilt, ...).", width=0.62, wrap=92,
            size=10.5)
    lesson.save(fig)


# ---------------------------------------------------------------- all of it
def make_flights(hit, audit, random_pads):
    """Every flight and measurement the weak-point pages show.

    hit:         flights.FirstHit (the Lesson 1 rocket)
    audit:       audit_weak_points.summary(...) over 40 rockets
    random_pads: audit_weak_points.random_pad_experiment(...)
    """
    plan = hit.plan
    pads = [fly_plan(plan, start=(START[0] + shift, START[1])) for shift in (-300, 0, 300)]
    calm_log = []
    calm_path, calm_angles, calm_status = fly_with_rule(hover_rule(HOVER_GOAL), CFG, START, thrust_log=calm_log)
    cut_flight, smooth_flight = fly_plan(cut(plan)), fly_plan(smoothed(plan))
    best = random_pads[False]["best_plans"]               # saved up to the first hit
    best_flights = [fly_plan(p) for p in best]
    first = len(best) - 1
    gens = [0, first // 3, 2 * first // 3, first]
    multi_plan = np.load(Path(__file__).parent / "data" / "multi_pad_plan.npy").astype(float)
    multi_flights = {x: fly_plan(multi_plan, start=(x, START[1])) for x in MULTI_PADS}
    multi_pad = [x for x, f in multi_flights.items() if f.status == HIT]
    multi_pad_frames = [len(multi_flights[x].path) - 1 for x in multi_pad]   # the frame it reached the target
    return dict(
        first_hit=hit,
        audit=audit,
        random_pads=random_pads,
        pads=pads,
        tilt_19=fly_plan(plan, make_config(start_angle=19.0)),
        tilt_21=fly_plan(plan, make_config(start_angle=21.0)),
        shift_20=fly_plan(plan, start=(START[0] + 20, START[1])),
        gust_plan=fly_with_gust(replay(plan)),
        gust_rule=fly_with_gust(hover_rule(HOVER_GOAL)),
        calm_rule=Flight(calm_path, calm_angles, np.array(calm_log), calm_status, np.inf),
        new_worlds=[fly_plan(plan, make_config(**changes)) for _, changes in NEW_WORLDS],
        same_situation=same_situation(pads[1]),
        clearance=wall_clearance(pads[1]),
        cut=cut_flight,
        cut_shift=max_distance(cut_flight, pads[1]),
        cut_lost_share=cut_lost_share(plan),
        multi_pad=multi_pad,
        multi_pad_frames=multi_pad_frames,
        improving=(gens, [best_flights[g] for g in gens]),
        smoothed=smooth_flight,
        smooth_shift=max_distance(smooth_flight, pads[1]),
        flights_per_second=flights_per_second())


def cut_lost_share(plan):
    """Share of frames for which turning that one frame's thrusters off loses the hit."""
    batch = np.repeat(plan[None], N_FRAMES, axis=0)
    batch[np.arange(N_FRAMES), np.arange(N_FRAMES)] = 0.0
    return float(np.mean(fly(batch, CFG).status != HIT))


def max_distance(a, b):
    """Largest distance between two flights over the frames both were still moving."""
    n = min(len(a.path), len(b.path)) - 1
    return float(np.hypot(*(a.path[:n] - b.path[:n]).T).max())


def flights_per_second(n=20000):
    """How many random flights the engine flies per second (the first, warm-up call is not timed)."""
    plans = np.random.default_rng(0).random((n, N_FRAMES, 4)) * MAX_THRUST
    fly(plans[:10], CFG)
    start = time.perf_counter()
    fly(plans, CFG)
    return n / (time.perf_counter() - start)


def check_facts(flights):
    """Every claim on the weak-point pages, checked against the flights. A failed check stops the build,
    so the PDF can never say something the physics doesn't show."""
    plan = flights["first_hit"].plan
    left, middle, right = flights["pads"]
    moving = lambda f: len(f.path) - 1                 # frames before it stopped (a rocket stops on its last frame)

    def fact(ok, claim):
        assert ok, f"weak-point claim no longer true: {claim}"

    fact(flights["flights_per_second"] > 1000, "thousands of flights a second")
    # 1 tied to one launch pad
    for f, shift in ((left, -300), (right, 300)):
        n = min(moving(f), moving(middle))
        fact(np.abs(f.path[:n] - middle.path[:n] - (shift, 0)).max() < 1e-6, "the path slides exactly 300 px")
    fact(middle.status == HIT and left.status == FLYING and right.status == CRASHED,
         "only the middle pad reaches the target")
    # 2 can't react
    gust, calm = flights["gust_plan"], middle
    fact(np.abs(gust.thrusts - plan).max() < 1e-8, "after the gust the plan's thrust is unchanged")
    fact((gust.path[GUST[0] + 1:moving(calm), 1] < calm.path[GUST[0] + 1:moving(calm), 1]).all(),
         "the plan stays pushed down")
    fact(gust.closest > TARGET_RADIUS, "the plan misses after the gust")
    rule = flights["gust_rule"]
    fact(rule.status != CRASHED and np.hypot(*(rule.end - HOVER_GOAL)) < 15, "the rule climbs back to its goal")
    fact(rule.thrusts[GUST[0] + 5].sum() > 1.5 * flights["calm_rule"].thrusts[GUST[0] + 5].sum(),
         "the rule pushes harder after the gust")
    # 3 fragile
    gap, gap_frame = flights["clearance"]
    corner = np.array(CFG.obstacles[0][:2])
    fact(gap < 5, "the evolved path squeezes past the corner")
    fact(flights["tilt_19"].status == CRASHED and np.hypot(*(flights["tilt_19"].end - corner)) < 40,
         "tilted 19° it hits the wall's corner")
    fact(flights["shift_20"].status == CRASHED, "20 px to the right it crashes")
    fact(flights["tilt_21"].status == FLYING, "tilted 21° it clears the wall and misses")
    # 4 huge genome
    cut_flight = flights["cut"]
    fact(np.array_equal(cut_flight.path[:CUT_COLUMN], middle.path[:CUT_COLUMN])
         and not np.array_equal(cut_flight.path[CUT_COLUMN], middle.path[CUT_COLUMN]),
         "a column is used on its own frame only")
    cut_gap = np.hypot(*(cut_flight.path[:moving(middle)] - middle.path[:moving(middle)]).T)
    fact(cut_gap.argmax() > N_FRAMES - 50, "the two flights are furthest apart at the very end")
    fact(cut_flight.status != HIT and flights["cut_shift"] < 10, "cutting this frame moves the path a little "
         "and loses the hit")
    fact(moving(middle) == N_FRAMES - 1 and flights["cut_lost_share"] > 0.5, "it hits on the last frame, so "
         "most single-frame cuts lose the hit")
    # 5 nothing carries over
    a, b = flights["same_situation"]
    fact(plan[b].sum() > 3 * plan[a].sum(), "same situation, very different thrust")
    fact(np.hypot(*(middle.path[b] - middle.path[a])) < 50, "the two look-alike frames are close in place too")
    # 6 jittery
    fact(jitter(plan) > 50 * jitter(flights["calm_rule"].thrusts), "the plan's thrust jumps far more than a rule's")
    fact(abs(smoothed(plan).sum() - plan.sum()) < 0.01 * plan.sum() and flights["smooth_shift"] < 10,
         "smoothing keeps the fuel and barely moves the path")
    # 7 new worlds
    fact(all(f.status != HIT for f in flights["new_worlds"]), "the plan fails in every new world")
    # the same claims over 40 rockets
    audit, pads = flights["audit"], flights["random_pads"]
    every = audit["all"]
    fact(every["n"] == 40, "the audit covers 40 rockets")
    fact(every["pads_never_hit"] == every["n"] and every["path_slid_exactly"] == every["n"],
         "no rocket hits from 300 px away, and every path slides exactly")
    fact(max(pads[True]["hit_rates"]) < 0.05 < 0.2 < min(pads[False]["hit_rates"]),
         "with a random pad every generation the GA (almost) never hits")
    multi = flights["multi_pad"]
    fact(2 <= len(multi) < len(MULTI_PADS) and max(multi) - min(multi) > 2 * TARGET_RADIUS,
         "one plan evolved for many pads hits from several of them, far apart, but not from all")
    fact(len(set(flights["multi_pad_frames"])) == len(multi), "it reaches the target at a different frame from each pad")
    fact(every["gust_missed"][-GUST[2]] == every["n"], "the small gust makes every rocket miss")
    fact(every["gust_all_directions_missed"] == every["n"], "the gust breaks every hit from any direction")
    fact(every["tilt_one_side_lost"] == every["n"] and every["tilt_loss_max"] <= 1.0,
         "less than 1° of tilt loses every hit")
    fact(every["cut_px_median"] < 5 and every["cut_lost_median"] > 0, "a cut frame moves the path a little, "
         "yet some cuts lose the hit")
    fact(every["smooth_max"] < 10 and every["smooth_fuel_change_max"] < 0.01, "smoothing keeps the fuel and "
         "never moves a path far")
    gens, paths = flights["improving"]
    fact(all(f.status != HIT for f in paths[:-1]) and paths[-1].status == HIT, "early best plans miss, then one hits")
    fixed, random = pads[False]["curve"], pads[True]["curve"]
    fact(np.mean(fixed[:10]) < 0.02 < 0.2 < np.mean(fixed[-100:]), "with one pad the hits rise from about 0")
    fact(np.mean(random[-100:]) < 0.05, "with random pads the hits stay near zero")
    fact(not CFG.random_start, "every generation starts from the same pad")
    fact(CFG.novelty_weight == 0.5, "parents are picked by score plus half as much novelty")
    again = fly_plan(plan)
    fact(np.array_equal(again.path, middle.path), "no randomness in a flight: the same plan flies the same path")
    population = audit["population_hits"]
    fact(sum(p["runs_with_a_hit"] == p["runs"] for p in population.values()) >= 1,
         "in some new world part of every evolved population still hits")


def add_pages(lesson, hit, audit, random_pads):
    """The weak-point pages, after checking every claim on them (arguments: see make_flights)."""
    plan = hit.plan
    flights = make_flights(hit, audit, random_pads)
    check_facts(flights)
    page_why_it_improves(lesson, flights)
    page_overview(lesson, plan, flights)
    page_tied_to_pad(lesson, flights)
    page_cant_react(lesson, flights)
    page_fragile(lesson, flights)
    page_huge_genome(lesson, plan, flights)
    page_no_carry_over(lesson, plan, flights)
    page_jittery(lesson, plan, flights)
    page_new_world(lesson, plan, flights)
    page_only_ga_learns(lesson, flights)
