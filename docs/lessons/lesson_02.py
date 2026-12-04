"""Build Lesson 2 (why your approach has to change) as a PDF.

    python docs/lessons/lesson_02.py        (from the project root)

Every flight in the pictures is real: the project's own physics, or the checked copy of it
in closed_loop_preview.py. The 40-rocket audit is read from data/weak_point_audit.pkl
(re-measure with: python docs/lessons/audit_weak_points.py --save).
"""
import sys
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from flights import first_hit  # noqa: E402
from pictures import arrow, box  # noqa: E402
import weak_points  # noqa: E402
from audit_weak_points import saved_results  # noqa: E402
from slides import BLUE, GREEN, MUTED, ORANGE, RED, Lesson, callout, text  # noqa: E402

from reflex_rockets import make_config  # noqa: E402

OUT = HERE / "Lesson_02_why_your_approach_has_to_change.pdf"
CFG = make_config()


def page_title(lesson):
    fig = lesson.page("Lesson 2: why your approach has to change",
                      "What the flight plan does well, where it fails, and why")
    text(fig, 0.04, 0.78, """
What you will learn

1.  Lesson 1 answers.

2.  How your GA learns: by choosing, between flights.

3.  The flight plan's strengths and its 8 weak points, each shown on
     real flights and checked on 40 rockets.

4.  The two roots behind the weak points.

5.  So what has to change: two changes, to test in the next lessons.
""", size=13.5, width=70)
    callout(fig, 0.04, 0.19, "Same as Lesson 1: read the left side and write your thoughts in the notes box.", width=0.6, wrap=78)
    lesson.save(fig)


def page_lesson1_answers(lesson):
    fig = lesson.page("Lesson 1 answers", "Compare with what you wrote; it's fine if your words are different")
    y = callout(fig, 0.04, 0.82, "1.  Same flight plan, different launch pad: do the thrusters fire the same "
                "way? Why?", width=0.62, color=MUTED, wrap=80)
    text(fig, 0.06, y - 0.02, "Yes, exactly the same, frame for frame. The thrust is read from "
         "plan[frame]: it depends only on the frame number, and the launch pad is not an input, so it can't "
         "change anything. The path has "
         "the same shape, only shifted, which is why the right-hand rocket flies into the wall.",
         size=12, width=84)
    y = callout(fig, 0.04, y - 0.20, "2.  Same controller, different launch pad: what makes the two rockets "
                "fly differently?", width=0.62, color=MUTED, wrap=80)
    text(fig, 0.06, y - 0.02, "What they sense. They start in different places, so the controller gets "
         "different numbers on the first frame and answers with different thrusts. From then on each "
         "rocket's own position and motion keep steering it. Same rule, different situation, "
         "different flight: that's feedback.", size=12, width=84)
    y = callout(fig, 0.04, y - 0.22, "3.  Which senses does a rocket need to hover?", width=0.62, color=MUTED,
                wrap=80)
    text(fig, 0.06, y - 0.02, "That one is Lesson 3: we'll answer it with an experiment instead of a guess.", size=12, width=84)
    lesson.save(fig)


def page_what_changes(lesson):
    fig = lesson.page("So what has to change?", "Two roots, two changes, each to be tested in the next lessons")
    ax = fig.add_axes([0.04, 0.40, 0.62, 0.44]); ax.set_xlim(-0.03, 1), ax.set_ylim(0, 1), ax.axis("off")
    ax.text(0.00, 0.95, "root", fontsize=10, color=MUTED, weight="bold")
    ax.text(0.37, 0.95, "change", fontsize=10, color=MUTED, weight="bold")
    ax.text(0.74, 0.95, "aimed at weak points", fontsize=10, color=MUTED, weight="bold")
    rows = [(0.55, "the thrusts are a\nfixed plan", "a controller that\nreads its senses", "1 pad, 2 gust,\n3 fragile, 5, 7",
             ORANGE, GREEN),
            (0.12, "one free row\nper frame", "one rule used\non every frame", "4 huge genome,\n5, 6 jitter",
             BLUE, GREEN)]
    for y, root, change, aims, c1, c2 in rows:
        box(ax, (0.00, y), 0.28, 0.28, root, c1, size=11)
        box(ax, (0.37, y), 0.28, 0.28, change, c2, size=11)
        ax.text(0.74, y + 0.14, aims, fontsize=11, va="center")
        arrow(ax, (0.29, y + 0.14), (0.36, y + 0.14))
        arrow(ax, (0.66, y + 0.14), (0.73, y + 0.14))
    text(fig, 0.04, 0.37, "Change 1 is the controller from Lesson 1: thrusts = rule(senses) instead of "
         "thrusts = plan[frame]. A gust, a new pad or a small error changes what it senses, so it changes "
         "what it does. Change 2 comes with it: the same rule, with its few numbers, decides every frame, "
         "instead of 5,200 numbers that each act once. Weak point 5 needs both: reading the situation, and one "
         "rule that answers it the same way every time.", size=10.5, width=96)
    callout(fig, 0.04, 0.24, "These are hypotheses, not promises. A controller can also be fragile or "
            "jittery; it reacts only to what it senses; and the GA still learns only between flights. "
            "Fragile's other cause, a score that never rewards room to spare, is touched by neither change. "
            "What stays: the world, the score and the GA.", width=0.62, wrap=92, size=10.5, color=RED)
    lesson.save(fig)


def main():
    hit = first_hit(CFG)
    audit, random_pads = saved_results()
    partial = OUT.with_suffix(".partial.pdf")      # replace the PDF only once it is complete
    with PdfPages(partial) as pdf:
        lesson = Lesson(pdf, 2, "why your approach has to change")
        page_title(lesson)
        page_lesson1_answers(lesson)
        weak_points.add_pages(lesson, hit, audit, random_pads)
        page_what_changes(lesson)
    partial.replace(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
