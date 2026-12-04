# Reflex Rockets: what we learn, step by step

Each lesson also comes as a PDF with pictures and a notes box on every page:
`docs/lessons/Lesson_NN_*.pdf` (rebuilt with `python docs/lessons/lesson_NN.py`).

## Lesson 1: open loop vs closed loop (2026-12-04)

**Open loop (Smart Rockets, now).** In `reflex_rockets/physics.py` a rocket's thrust each
frame comes from its flight plan:

```python
t1, t2, t3, t4 = thrust_schedules[i, t, 0], ..., thrust_schedules[i, t, 3]
```

It depends only on which rocket (`i`) and which frame (`t`), never on where the rocket is or
how it moves. Like walking with eyes shut, counting steps.

**Closed loop (Reflex Rockets, the goal).**

```python
senses = what_the_rocket_senses(x, y, vx, vy, theta, omega)   # about 8 numbers
t1, t2, t3, t4 = controller(senses)
```

The thrust now depends on the rocket's state. The path from "what it senses" back into
"what it does" is called **feedback**.

```
   open loop                           closed loop

   flight plan ──► thrust ──► physics  controller ──► thrust ──► physics
                                          ▲                          │
                                          └──── what it senses ◄─────┘
```

**Correction: spins.** I first said a controller would let rockets spin many times. Checked
against the physics: spin drag caps the spin speed at 0.0113 rad/frame, so even both right
thrusters at full power for the whole flight give at most **2.15 turns**, with or without a
controller. That is a ceiling (spin only): the real rocket flown that way crashes at frame 477
after 0.68 turns. A controller's real strength is reacting (holding a spot from any start), not
breaking the physics. For later: the behaviour map's columns beyond ±3 turns can never be filled;
2 to 3 turns would need almost the full spin all flight.

**Genome size.** Flight plan: 1300 × 4 = 5,200 numbers. Tiny neural net (for example 8 senses → 12 hidden →
4 thrusts): 160 weights and biases, each used on every frame. Lesson 3 chooses the real senses.

**Next:** choose which senses the rocket gets, and why each one matters.

## Lesson 2: why your approach has to change (2026-12-04)

PDF: `docs/lessons/Lesson_02_why_your_approach_has_to_change.pdf` (13 pages), built by `lesson_02.py`
in ~10 s. The 40-rocket audit is measured once and saved (`data/weak_point_audit.pkl`); re-measure with
`python docs/lessons/audit_weak_points.py --save` (~2.5 min). `check_facts` still checks every claim
against the saved numbers at each build.

Order: Lesson 1 answers; How your GA learns; overview; weak points 1-8; So what has to change?

**Weak point 8: only the GA learns, the rocket never does.** Two roots, not one:
- a fixed plan, decided before the flight -> weak points 1, 2, 3 (no correction), 5, 7;
- one free row per frame, each mutated at random -> weak points 4, 6;
- fragile also has a third cause: the score never rewards room to spare.

**So what has to change?** (hypotheses to test, not promises): root 1 -> a controller that reads its
senses (weak points 1, 2, 3, 5, 7); root 2 -> one rule used on every frame (4, 5, 6). Weak point 5 needs
both. A controller can also be fragile or jittery, reacts only to what it senses, and the GA still learns
only between flights.

**How the GA chooses parents:** a contest of 3 random rockets, judged by rank in score + 0.5 × rank in
novelty (`population.py`, `_next_generation`). So closer rockets *and* new routes get more children.

**Lesson 1 answers.** (1) Same plan, any pad: identical thrusts, because the pad isn't in
`plan[frame]`. (2) Same controller, different pads: they sense different numbers, so they get
different thrusts. That is feedback.

**Your approach today (the flight plan): 8 weak points** (overview on PDF page 4, one page each on 5-12). Shown on the Lesson 1
rocket and checked on 40 rockets (first hit + best rocket 200 generations later, 20 GA runs). Every
claim is asserted by `check_facts` in `docs/lessons/weak_points.py` at each build.
Current facts:
1. Tied to one pad: the path slides exactly; none of 40 hits from 300 px away. Random pad every
   generation: 0.5-1.5% hit (4 GA runs) vs 33-40% fixed. NOT "never": one plan evolved for 9 fixed
   pads at once hits from 4 of them (pads at x = 150 to 488), meeting the target at different frames
   (`data/multi_pad_plan.npy`, made by `multi_pad_search`, reproduces exactly).
2. Can't react: a 0.1 px/frame gust at frame 500 breaks all 40 hits, from any of 4 directions
   (also at frames 100, 300; later gusts matter less: at frame 900, 5-31 of 40). Smallest breaking
   gust: median 0.046.
3. Fragile: a fixed plan can't correct a small error, and the path clears the wall by only
   2.6 px. The smallest change that loses a hit is a median 0.1° of tilt (max 0.45°) or 1 px of
   start (max 11 px).
4. Huge genome: 5,200 numbers, each used on one frame only. Cutting one frame moves the path ~1 px,
   but the Lesson 1 rocket (hits on the last frame) loses its hit for 79% of single-frame cuts;
   typical rocket 8%.
5. Nothing carries over: frames 184/317 have nearly the same tilt and spin and are only 33 px apart
   (but speed 0.19 vs 0.31 px/frame), thrust 6x different (pair found by searching; stated on the page).
6. Jittery: each thruster jumps 0.030 per frame (total thrust 0.059); smoothing keeps fuel to 0.04%,
   path moves median 1.7 px (max 7.8).
7. A new world breaks the PLAN (39/40/29/40 of 40). NOT "starting over": the GA's varied
   population still holds hitting plans in 3 of 4 worlds, and recovers from the longer wall in a
   median 105 generations vs 334 from random plans (one-off test, 5 runs).
Page 3, "How your GA learns": the GA adapts between flights by choosing lists;
it only learns what stays the same (fixed pad: hits rise to ~40%; random pad: stay near 0).
A flight plan = a function of time only (frame -> thrusts); a controller = a function of the senses.

**Removed after checking:** "first hit only just succeeds (0.3 px)" (hit-detection artifact).

**Verified in the code: what a flight-plan number is** (2026-12-04)
- Thrust value = `thrust_schedules[i, t, k]` (physics.py line 258): rocket i, frame t, thruster k.
  Nothing else: no position, speed or angle; the physics doesn't change the value.
- Generation 0: all values random in [0, 0.1) (`genetics.random_thrust_schedules`); nobody sets them.
- The GA works slot by slot: a child copies `parents[source, t, k]`, sometimes plus a small offset.
- The thrust's EFFECT also depends on the rocket's angle at that frame: the push goes along
  (-sin θ, cos θ), and θ comes from all earlier thrusts. So each number's effect depends on the
  numbers before it.
- Dial analogy (weak point 4): to the GA, the plan is 5,200 dials (one per thruster per frame),
  starting random and turned by trial and selection. Caveats: the dials are not independent, and
  many settings reach the target (not one combination like a lock).
