"""Build Lesson 1 (open loop vs closed loop) as a PDF.

    python docs/lessons/lesson_01.py        (from the project root)

Every flight in the pictures is real: the project's own physics, or the checked copy of it
in closed_loop_preview.py.
"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from flights import find_hitting_plan  # noqa: E402
from closed_loop_preview import check_same_physics, fly_with_rule, hover_rule  # noqa: E402
from pictures import arrow, box, draw_path, world_axes  # noqa: E402
from slides import (ACCENT, BLUE, GREEN, INK, LINE, MUTED, ORANGE, Lesson,  # noqa: E402
                    callout, code, text)

from reflex_rockets import make_config  # noqa: E402
from reflex_rockets.config import (CRASHED, HIT, INV_MASS, MAX_THRUST, N_FRAMES, START,  # noqa: E402
                                   THRUSTER_X, TORQUE_SCALE)
from reflex_rockets.physics import TRAITS, fly  # noqa: E402
from reflex_rockets.qd import DESCRIPTORS  # noqa: E402

OUT = HERE / "Lesson_01_open_vs_closed_loop.pdf"
CFG = make_config()
PADS = [(300.0, 100.0), START, (900.0, 100.0)]
PAD_COLOURS = [BLUE, GREEN, ORANGE]
HOVER_GOAL = (600.0, 250.0)


# ---------------------------------------------------------------- data
def max_spin():
    """Spin speed and turns, frame by frame, with both right thrusters at full power."""
    push = INV_MASS * TORQUE_SCALE * MAX_THRUST * (THRUSTER_X[0] + THRUSTER_X[1])
    omega, theta, speeds, turns = 0.0, 0.0, [], []
    for _ in range(N_FRAMES):
        new = omega * (1 - CFG.angular_drag) + push
        theta += (omega + new) / 2
        omega = new
        speeds.append(omega)
        turns.append(theta / (2 * math.pi))
    return np.array(speeds), np.array(turns), push / CFG.angular_drag


def max_spin_flight():
    """The same hardest spin flown by the real engine: (frame it stopped, status, net turns by then)."""
    plan = np.zeros((1, N_FRAMES, 4))
    plan[0, :, :2] = np.nextafter(MAX_THRUST, 0)          # T1, T2 as hard as they go; T3, T4 off
    result = fly(plan, CFG)
    return int(result.end_frame[0]), int(result.status[0]), float(result.traits[0, TRAITS.index("net_turns")])


# ---------------------------------------------------------------- pages
def page_title(lesson):
    fig = lesson.page("Lesson 1: open loop vs closed loop",
                      "Why our rockets can't react yet, and what changes when they can")
    text(fig, 0.04, 0.78, """
What you will learn

1.  Where a rocket's thrust comes from today, in the real code.

2.  An experiment: the same flight plan from three launch pads.

3.  Open loop and closed loop, and the word "feedback".

4.  A preview: a feedback rule that holds a rocket in the air.

5.  Checking an idea against the physics (and finding it was wrong).

6.  What evolution will change: 5,200 numbers become about 160.
""", size=13.5, width=70)
    callout(fig, 0.04, 0.19, "How to use this PDF: read the left side, then write what you understood in "
            "your own words in the notes box. Questions are in orange boxes.", width=0.6, wrap=78)
    lesson.save(fig)


def page_flight_plan(lesson, plan):
    fig = lesson.page("1. Today the thrust comes from a list",
                      "Each rocket carries a flight plan: 1300 frames × 4 thrusters")
    y = code(fig, 0.04, 0.82, """
# reflex_rockets/physics.py, every frame t, for rocket i:
t1, t2, t3, t4 = (thrust_schedules[i, t, 0], thrust_schedules[i, t, 1],
                  thrust_schedules[i, t, 2], thrust_schedules[i, t, 3])
""", width=0.62)
    ax = fig.add_axes([0.09, 0.30, 0.55, y - 0.36])
    image = ax.imshow(plan.T, aspect="auto", cmap="Oranges", vmin=0, vmax=MAX_THRUST, interpolation="nearest")
    ax.set_yticks(range(4)), ax.set_yticklabels(["T1 right", "T2 right", "T3 left", "T4 left"])
    ax.set_xlabel("frame t")
    ax.set_title("A real flight plan (the first one in Experiment A): darker = harder push", fontsize=11.5,
                 loc="left", color=MUTED)
    fig.colorbar(image, ax=ax, fraction=0.03, pad=0.01).outline.set_visible(False)
    callout(fig, 0.04, 0.20, "The thrust depends on only two things: which rocket (i) and which frame (t). "
            "Where the rocket is, how fast it moves, which way it points: none of it is used.", width=0.62)
    lesson.save(fig)


def page_experiment_a(lesson, plan):
    fig = lesson.page("2. Experiment A: one flight plan, three launch pads",
                      "This plan was evolved to reach the target from the middle pad")
    ax = world_axes(fig, [0.04, 0.33, 0.40, 0.50], CFG)
    results = [fly(plan[None].astype(np.float64), CFG, start=pad, record=True) for pad in PADS]
    for result, colour in zip(results, PAD_COLOURS):
        end = result.end_frame[0] + 1
        draw_path(ax, result.path[0, :end], colour, result.status[0] == CRASHED)
    labels = []
    for pad, result, colour in zip(PADS, results, PAD_COLOURS):
        outcome = {HIT: "reached the target", CRASHED: "crashed"}.get(int(result.status[0]), "ran out of time")
        labels.append((f"pad x = {pad[0]:.0f}: {outcome}", colour))
    for k, (label, colour) in enumerate(labels):
        fig.text(0.455, 0.80 - k * 0.045, "●  " + label, color=colour, fontsize=11, weight="bold")
    text(fig, 0.46, 0.64, "Same thrust on every frame, so the same shape of path, just shifted. Only the "
         "middle pad leads around the wall.", size=12, width=30)

    ax2 = fig.add_axes([0.08, 0.13, 0.36, 0.15])
    for result, colour, style in zip(results, PAD_COLOURS, ["-", "--", ":"]):
        end = result.end_frame[0] + 1
        ax2.plot(range(end), plan[:end, 0], color=colour, lw=1.6, ls=style)
    ax2.set_ylabel("T1 thrust", fontsize=10), ax2.set_xlabel("frame", fontsize=10)
    ax2.set_title("Thruster T1 for the three rockets: one line on top of another", fontsize=10.5, loc="left",
                  color=MUTED)
    callout(fig, 0.46, 0.30, "Question: why does the right-hand rocket fly into trouble even though its "
            "plan is a 'good' plan?", width=0.20, wrap=28, size=11.5)
    lesson.save(fig)


def page_loop_diagram(lesson):
    fig = lesson.page("3. Open loop and closed loop", "The new idea is one arrow: feedback")
    for k, (title, closed) in enumerate([("Open loop (now)", False), ("Closed loop (Reflex Rockets)", True)]):
        ax = fig.add_axes([0.04, 0.50 - k * 0.38, 0.62, 0.34])
        ax.set_axis_off(), ax.set_xlim(0, 10), ax.set_ylim(0, 4)
        ax.text(0, 3.75, title, fontsize=14, weight="bold", color=ACCENT if closed else MUTED)
        box(ax, (0.2, 1.6), 2.4, 1.2, "controller" if closed else "flight plan\n(fixed list)",
            GREEN if closed else MUTED)
        box(ax, (3.8, 1.6), 1.8, 1.2, "thrust", BLUE)
        box(ax, (6.8, 1.6), 2.4, 1.2, "physics", ORANGE)
        arrow(ax, (2.7, 2.2), (3.7, 2.2)), arrow(ax, (5.7, 2.2), (6.7, 2.2))
        if closed:
            ax.annotate("", xy=(1.4, 1.5), xytext=(8.0, 1.5),
                        arrowprops=dict(arrowstyle="-|>", lw=2.2, color=ACCENT, mutation_scale=18,
                                        connectionstyle="bar,fraction=-0.25"))
            ax.text(4.7, 0.25, "what it senses: angle, spin, speed, height, position",
                    ha="center", fontsize=11.5, color=ACCENT)
        else:
            ax.text(4.7, 0.8, "nothing comes back: the plan never hears what happened",
                    ha="center", fontsize=11.5, color=MUTED)
    lesson.save(fig)


def page_experiment_b(lesson):
    fig = lesson.page("4. Preview: a rule that listens",
                      "A hand-written feedback rule, flown with the same physics, from the same three pads")
    ax = world_axes(fig, [0.04, 0.36, 0.38, 0.47], CFG)
    ax.plot(*HOVER_GOAL, "+", color=INK, ms=18, mew=2)
    ax.text(HOVER_GOAL[0] + 30, HOVER_GOAL[1] + 30, "goal", fontsize=10)
    flights = [fly_with_rule(hover_rule(HOVER_GOAL), CFG, pad) for pad in PADS]
    for (path, _, status), colour in zip(flights, PAD_COLOURS):
        draw_path(ax, path, colour, status == CRASHED)
    distances = [np.hypot(path[:, 0] - HOVER_GOAL[0], path[:, 1] - HOVER_GOAL[1]) for path, _, _ in flights]
    starts = [math.hypot(pad[0] - HOVER_GOAL[0], pad[1] - HOVER_GOAL[1]) for pad in PADS]
    assert all(status != CRASHED and d[-1] < start / 2
               for (_, _, status), d, start in zip(flights, distances, starts)), \
        "claim no longer true: every rule flight ends much closer to the goal than it started"

    ax2 = fig.add_axes([0.08, 0.12, 0.34, 0.17])
    for d, colour in zip(distances, PAD_COLOURS):
        ax2.plot(d, color=colour, lw=1.6)
    ax2.set_ylabel("distance to goal (px)", fontsize=10), ax2.set_xlabel("frame", fontsize=10)
    ax2.set_ylim(0, None)

    y = code(fig, 0.45, 0.83, """
every frame, from its senses:
 too low / falling?
     -> push harder
 right of the goal?
     -> lean left
 wrong lean / spinning?
     -> fire one side more
""", width=0.22, size=10)
    left, middle, right = (f"{d[-1]:.0f}" for d in distances)
    text(fig, 0.45, y - 0.03, "Three different starts, one rule, and all three are steered toward the goal "
         f"(on the last frame, left to right: {left}, {middle} and {right} px away). Not perfect, but the rule "
         "corrects itself because it reads "
         "where the rocket is.\n\n"
         "I wrote this rule by hand to show the idea. In the project, evolution will have to find "
         "its own rules.", size=11.5, width=31)
    lesson.save(fig)


def page_spin_check(lesson):
    speeds, turns, top = max_spin()
    crash_frame, status, real_turns = max_spin_flight()
    assert status == CRASHED and real_turns < turns[-1], "claim no longer true: the real spinning rocket crashes"
    turn_edges = next(d for d in DESCRIPTORS if d.name == "net_turns").edges
    beyond = min(e for e in turn_edges if e > turns[-1])          # first map edge the spin can never reach
    below = max(e for e in turn_edges if e < turns[-1])
    fig = lesson.page("5. Checking an idea against the physics",
                      "Earlier I said a controller would let rockets spin many times. Is that true?")
    ax = fig.add_axes([0.08, 0.50, 0.25, 0.27])
    ax.plot(speeds, color=BLUE, lw=2), ax.axhline(top, color=MUTED, ls=":")
    ax.set_title("spin speed (rad/frame)", fontsize=11, loc="left", color=MUTED), ax.set_xlabel("frame")
    ax.text(N_FRAMES * 0.35, top * 0.82, f"top speed {top:.4f}", fontsize=10, color=MUTED)
    ax2 = fig.add_axes([0.41, 0.50, 0.25, 0.27])
    ax2.plot(turns, color=ORANGE, lw=2)
    ax2.set_title("turns so far", fontsize=11, loc="left", color=MUTED), ax2.set_xlabel("frame")
    ax2.text(N_FRAMES * 0.98, turns[-1], f"{turns[-1]:.2f} turns", fontsize=11, ha="right", va="bottom",
             weight="bold")
    text(fig, 0.04, 0.40, "The test: both right thrusters at full power for the whole flight, the hardest "
         "possible spin. Spin drag (1% per frame) caps the spin speed, so no rocket can turn more than "
         f"{turns[-1]:.2f} times in one flight, with or without a controller. That is a ceiling: these charts "
         f"count the spin only. The real rocket flown this way crashes at frame {crash_frame}, after "
         f"{real_turns:.2f} turns.", size=12.5, width=82)
    callout(fig, 0.04, 0.24, "What we learn: I was wrong about spins. Check ideas against the real numbers "
            "before building on them. A controller's real strength is reacting (like holding a spot, page 5), "
            f"not breaking the physics. For later: the behaviour map's columns beyond ±{beyond:g} turns can "
            f"never be filled; {below:g} to {beyond:g} turns would need almost the full spin all flight.",
            width=0.62, wrap=84, size=12)
    lesson.save(fig)


def page_genome(lesson, plan):
    fig = lesson.page("6. What evolution will change", "From a long list of thrusts to the weights of a tiny net")
    ax = fig.add_axes([0.04, 0.50, 0.62, 0.22])
    ax.imshow(plan.T, aspect="auto", cmap="Oranges", vmin=0, vmax=MAX_THRUST, interpolation="nearest")
    ax.set_yticks([]), ax.set_xticks([0, 650, 1299])
    ax.set_title("Flight plan: 1300 × 4 = 5,200 numbers, each used on ONE frame", fontsize=12.5, loc="left")

    ax2 = fig.add_axes([0.06, 0.10, 0.34, 0.32])
    ax2.set_axis_off(), ax2.set_xlim(-0.3, 2.3), ax2.set_ylim(-0.5, 11.5)
    layers = [8, 12, 4]
    names_in = ["sin angle", "cos angle", "spin", "speed x", "speed y", "height", "x", "wall dist"]
    names_out = ["T1", "T2", "T3", "T4"]
    ys = [np.linspace(11, 0, n) if n > 4 else np.linspace(8.5, 2.5, n) for n in layers]
    ys[0] = np.linspace(10, 1, 8)
    for col in range(2):
        for a in ys[col]:
            for b in ys[col + 1]:
                ax2.plot([col, col + 1], [a, b], color=LINE, lw=0.5, zorder=1)
    for col, (n, y) in enumerate(zip(layers, ys)):
        ax2.scatter([col] * n, y, s=90, color=[GREEN, BLUE, ORANGE][col], zorder=2)
    for name, y in zip(names_in, ys[0]):
        ax2.text(-0.1, y, name, ha="right", va="center", fontsize=9)
    for name, y in zip(names_out, ys[2]):
        ax2.text(2.1, y, name, va="center", fontsize=9.5)
    weights = 8 * 12 + 12 + 12 * 4 + 4
    text(fig, 0.42, 0.40, f"A tiny neural net, for example 8 senses in, 12 hidden, 4 thrusts out "
         f"(Lesson 3 chooses the real senses).\n\n"
         f"8×12 + 12 + 12×4 + 4 = {weights} numbers (weights and biases), each used on EVERY frame.\n\n"
         "Fewer numbers, but each one shapes the whole flight. We'll learn how a net turns senses "
         "into thrust in a later lesson.", size=11.5, width=34)
    lesson.save(fig)


def main():
    plan = find_hitting_plan(CFG)
    difference = check_same_physics(plan, CFG, START)
    # tiny rounding differences add up over ~1000 frames; 0.001 px is far below anything visible
    assert difference < 1e-3, f"preview physics differs from the engine by {difference} px"
    partial = OUT.with_suffix(".partial.pdf")      # replace the PDF only once it is complete
    with PdfPages(partial) as pdf:
        lesson = Lesson(pdf, 1, "open loop vs closed loop")
        page_title(lesson)
        page_flight_plan(lesson, plan)
        page_experiment_a(lesson, plan)
        page_loop_diagram(lesson)
        page_experiment_b(lesson)
        page_spin_check(lesson)
        page_genome(lesson, plan)
    partial.replace(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
