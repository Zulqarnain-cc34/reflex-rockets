"""Do the weak points hold for other rockets, not just the Lesson 1 rocket?

    python docs/lessons/audit_weak_points.py           print the audit (from the project root)
    python docs/lessons/audit_weak_points.py --save    measure again and save it for the lessons (~4 min)

The lessons read the saved results (data/weak_point_audit.pkl), so building a PDF doesn't re-run the audit.

For each GA seed it takes two rockets:
    "first"  the first rocket that hit the target (like the Lesson 1 rocket)
    "later"  the best rocket after EXTRA_GENERATIONS more generations of evolution
and repeats every weak-point experiment on both. It prints one line per rocket and a summary.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from closed_loop_preview import fly_with_rule, replay  # noqa: E402
from weak_points import (CFG, EXTRA_GENERATIONS, MULTI_PADS, NEW_WORLDS, RANDOM_PAD_GENERATIONS,  # noqa: E402
                         fly_plan, jitter, max_distance, same_situation, smoothed, wall_clearance)

from reflex_rockets import Population, genetics, make_config  # noqa: E402
from reflex_rockets.config import CRASHED, FLYING, HIT, N_FRAMES, START, TARGET, TARGET_RADIUS  # noqa: E402
from reflex_rockets.fitness import fitness  # noqa: E402
from reflex_rockets.physics import fly  # noqa: E402

GUSTS = (0.05, 0.1, 0.2, 0.5)        # px/frame pushed down at GUST_FRAME
GUST_FRAME = 500
GUST_DIRECTIONS = {"down": (0, -1), "up": (0, 1), "left": (-1, 0), "right": (1, 0)}
TILT_STEPS = np.arange(0.05, 3.001, 0.05)     # degrees tried, smallest first, to find what loses the hit
SHIFT_STEPS = np.arange(0.5, 30.01, 0.5)      # px tried, the same way
RANDOM_PAD_SEEDS = (0, 1, 2, 3)
SAVED = HERE / "data" / "weak_point_audit.pkl"
N_SEEDS = 20


def two_rockets(seed):
    """(first hitting plan, best plan after EXTRA_GENERATIONS more generations, generation of the first hit,
    the whole population the best plan came from), or None if no hit."""
    population = Population(CFG, seed=seed)
    first = None
    for generation in range(400 + EXTRA_GENERATIONS):
        flown = population.thrust_schedules.copy()
        result, _ = population.step()
        if first is None:
            hits = np.flatnonzero(result.status == HIT)
            if len(hits):
                first, first_generation = flown[hits[0]], generation
        elif generation >= first_generation + EXTRA_GENERATIONS:
            best = flown[np.argmax(result.fitness)]
            return first.astype(float), best.astype(float), first_generation, flown.astype(float)
    return None


def outcome(flight):
    return {HIT: "hit", CRASHED: "crash", FLYING: "miss"}[flight.status]


def gust_closest(plan, push, direction=(0, -1)):
    """Closest pass to the target after a gust at GUST_FRAME. (fly_with_rule never stops at the target, so a
    hit is a closest pass under TARGET_RADIUS before any crash.)"""
    kick = (GUST_FRAME, push * direction[0], push * direction[1])
    path, _, _ = fly_with_rule(replay(plan), CFG, START, kick=kick)
    return float(np.hypot(path[:, 0] - TARGET[0], path[:, 1] - TARGET[1]).min())


def smallest_gust(plan, largest=0.1, halvings=10):
    """The smallest downward gust at GUST_FRAME that makes the plan miss (px/frame, to within largest/2**halvings)."""
    low, high = 0.0, largest
    for _ in range(halvings):
        middle = (low + high) / 2
        low, high = (middle, high) if gust_closest(plan, middle) < TARGET_RADIUS else (low, middle)
    return high


def smallest_loss(fly_changed, steps):
    """The first step (either sign) at which the changed flight no longer hits; inf if none does."""
    return next((float(s) for s in steps if any(fly_changed(sign * s).status != HIT for sign in (1, -1))),
                float("inf"))


def cut_one_frame(plan):
    """Fly the plan once per frame with that one frame's 4 thrusts set to zero.
    Returns (share of frames whose cut loses the hit, median of the largest path move each cut causes)."""
    base = fly(plan[None], CFG, record=True)
    batch = np.repeat(plan[None], N_FRAMES, axis=0)
    batch[np.arange(N_FRAMES), np.arange(N_FRAMES)] = 0.0
    cut = fly(batch, CFG, record=True)
    moving = np.minimum(cut.end_frame, base.end_frame[0])
    moves = [np.hypot(*(cut.path[k, :n] - base.path[0, :n]).T).max() if n else 0.0 for k, n in enumerate(moving)]
    return float(np.mean(cut.status != HIT)), float(np.median(moves))


def audit(plan):
    """Every weak-point measurement for one flight plan, as a dict."""
    base = fly_plan(plan)
    row = dict(base=outcome(base), hit_frame=len(base.path) - 1, margin=TARGET_RADIUS - base.closest)
    row["pads"] = "/".join(outcome(fly_plan(plan, start=(START[0] + s, START[1]))) for s in (-300, 300))
    row["shift_px_kept"] = all(
        np.abs(f.path[:n] - base.path[:n] - (s, 0)).max() < 1e-6
        for s in (-300, 300)
        for f in [fly_plan(plan, start=(START[0] + s, START[1]))]
        for n in [min(len(f.path), len(base.path)) - 1])
    row["gusts_missed"] = "".join("x" if gust_closest(plan, g) > TARGET_RADIUS else "." for g in GUSTS)
    row["gust_directions_missed"] = sum(gust_closest(plan, 0.1, d) > TARGET_RADIUS for d in GUST_DIRECTIONS.values())
    row["smallest_gust"] = smallest_gust(plan)
    row["tilt_loss"] = smallest_loss(lambda d: fly_plan(plan, make_config(start_angle=20.0 + d)), TILT_STEPS)
    row["shift_loss"] = smallest_loss(lambda s: fly_plan(plan, start=(START[0] + s, START[1])), SHIFT_STEPS)
    row["tilt"] = "/".join(outcome(fly_plan(plan, make_config(start_angle=a))) for a in (19.0, 21.0))
    row["move20"] = "/".join(outcome(fly_plan(plan, start=(START[0] + s, START[1]))) for s in (-20, 20))
    row["clearance"] = wall_clearance(base)[0]
    row["cut_lost_share"], row["cut_median_px"] = cut_one_frame(plan)
    row["smooth_fuel_change"] = abs(smoothed(plan).sum() - plan.sum()) / plan.sum()
    smooth = fly_plan(smoothed(plan))
    row["smooth_px"], row["smooth"] = max_distance(smooth, base), outcome(smooth)
    row["jitter"] = jitter(plan)
    row["worlds_failed"] = "".join("x" if fly_plan(plan, make_config(**c)).status != HIT else "."
                                   for _, c in NEW_WORLDS)
    pair = same_situation(base)
    row["same_ratio"] = (max(plan[pair[0]].sum(), plan[pair[1]].sum())
                         / max(min(plan[pair[0]].sum(), plan[pair[1]].sum()), 1e-9)) if pair else float("nan")
    return row


def run_audit(n_seeds=20, verbose=False):
    """Audit rows (dicts) for the first and the later rocket of every seed that reached a hit."""
    rows = []
    for seed in range(n_seeds):
        rockets = two_rockets(seed)
        if rockets is None:
            continue
        first, later, generation, population = rockets
        for kind, plan in (("first", first), ("later", later)):
            rows.append(dict(seed=seed, kind=kind, generation=generation, **audit(plan)))
            if kind == "later":                    # does anyone in the population still hit in a new world?
                rows[-1]["population_hits"] = {name: float(np.mean(fly(population, make_config(**c)).status == HIT))
                                               for name, c in NEW_WORLDS}
            if verbose:
                print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in rows[-1].items()),
                      flush=True)
    return rows


def summary(rows):
    """The numbers the lesson quotes, for all rockets and per kind ('first', 'later')."""
    def numbers(group):
        count = lambda test: sum(bool(test(r)) for r in group)
        return dict(
            n=len(group),
            pads_never_hit=count(lambda r: "hit" not in r["pads"]),
            path_slid_exactly=count(lambda r: r["shift_px_kept"]),
            gust_missed={g: count(lambda r, k=k: r["gusts_missed"][k] == "x") for k, g in enumerate(GUSTS)},
            tilt_one_side_lost=count(lambda r: r["tilt"].count("hit") < 2),
            gust_all_directions_missed=count(lambda r: r["gust_directions_missed"] == len(GUST_DIRECTIONS)),
            smallest_gust_median=float(np.median([r["smallest_gust"] for r in group])),
            tilt_loss_median=float(np.median([r["tilt_loss"] for r in group])),
            tilt_loss_max=float(max(r["tilt_loss"] for r in group)),
            shift_loss_median=float(np.median([r["shift_loss"] for r in group])),
            shift_loss_max=float(max(r["shift_loss"] for r in group)),
            cut_lost_median=float(np.median([r["cut_lost_share"] for r in group])),
            cut_lost_max=float(max(r["cut_lost_share"] for r in group)),
            cut_px_median=float(np.median([r["cut_median_px"] for r in group])),
            smooth_fuel_change_max=float(max(r["smooth_fuel_change"] for r in group)),
            move20_one_side_lost=count(lambda r: r["move20"].count("hit") < 2),
            clearance_median=float(np.median([r["clearance"] for r in group])),
            smooth_median=float(np.median([r["smooth_px"] for r in group])),
            smooth_max=float(max(r["smooth_px"] for r in group)),
            smooth_still_hit=count(lambda r: r["smooth"] == "hit"),
            same_ratio_median=float(np.nanmedian([r["same_ratio"] for r in group])),
            world_failed={name: count(lambda r, k=k: r["worlds_failed"][k] == "x")
                          for k, (name, _) in enumerate(NEW_WORLDS)})
    later = [r for r in rows if r["kind"] == "later"]
    population_hits = {name: [r["population_hits"][name] for r in later] for name, _ in NEW_WORLDS}
    return dict(all=numbers(rows), first=numbers([r for r in rows if r["kind"] == "first"]), later=numbers(later),
                population_hits={name: dict(median=float(np.median(v)), runs_with_a_hit=sum(x > 0 for x in v),
                                            runs=len(v)) for name, v in population_hits.items()})


def random_pad_experiment(generations=RANDOM_PAD_GENERATIONS, seeds=RANDOM_PAD_SEEDS, last=100):
    """For each GA seed, with the same pad every generation and with a new random pad every generation:
    the share of rockets hitting in the last `last` generations, and the most pads (of 9) any final rocket
    hits from. Returns {random_start: dict(hit_rates=[one per seed], most_pads=max over seeds,
    curve=share hitting in every generation of the first seed)}; the same-pad entry also has
    best_plans: the best plan of every generation of the first seed."""
    out = {}
    pads = np.linspace(150, 1050, 9)
    for random_start in (False, True):
        cfg = make_config(random_start=random_start)
        rates, most, curve, best_plans = [], 0, None, []
        for seed in seeds:
            population = Population(cfg, seed=seed)
            share = []
            for _ in range(generations):
                flown = population.thrust_schedules.copy()
                result, _ = population.step()
                share.append(float(np.mean(result.status == HIT)))
                if seed == seeds[0] and not random_start:
                    best_plans.append(flown[np.argmax(result.fitness)].astype(float))
            hits = np.array([fly(population.thrust_schedules, cfg, start=(x, START[1])).status == HIT for x in pads])
            rates.append(float(np.mean(share[-last:]))); most = max(most, int(hits.sum(0).max()))
            curve = share if curve is None else curve
        out[random_start] = dict(hit_rates=rates, most_pads=most, curve=curve)
        if not random_start:
            out[random_start]["best_plans"] = best_plans
    return out


def multi_pad_search(pads=MULTI_PADS, generations=3000, seed=0, population_size=100):
    """Evolve ONE plan to hit from several fixed pads at once (each rocket is flown from every pad; its score is
    its worst fitness, plus a little of its mean, plus 1 per pad it hits from). Returns the plan that hits from
    the most pads. This made data/multi_pad_plan.npy (about 10 minutes); the lesson only re-flies that file."""
    cfg = make_config(population_size=population_size)
    rng = np.random.default_rng(seed)
    plans = genetics.random_thrust_schedules(rng, cfg.population_size)
    best, best_count = None, -1
    for _ in range(generations):
        results = [fly(plans, cfg, start=(x, START[1])) for x in pads]
        fits = np.array([fitness(r, cfg) for r in results])
        hits = np.array([r.status == HIT for r in results]).sum(0)
        if hits.max() > best_count:
            best, best_count = plans[int(hits.argmax())].copy(), int(hits.max())
        if best_count == len(pads):
            break
        score = fits.min(0) + 0.1 * fits.mean(0) + hits
        plans = genetics.next_generation(rng, plans, score, np.argsort(score)[-cfg.n_elites:], cfg)
    return best


def measure_and_save():
    """Run the whole audit and the random-pad experiment once and save what the lessons need."""
    audit, random_pads = summary(run_audit(N_SEEDS)), random_pad_experiment()
    best = random_pads[False]["best_plans"]
    first = next(g for g, plan in enumerate(best) if fly_plan(plan).status == HIT)
    random_pads[False]["best_plans"] = best[:first + 1]          # the pages only show up to the first hit
    SAVED.parent.mkdir(exist_ok=True)
    with open(SAVED, "wb") as f:
        pickle.dump(dict(audit=audit, random_pads=random_pads), f)
    return audit, random_pads


def saved_results():
    """(audit summary, random-pad experiment), from the saved file; measured and saved first if missing."""
    if not SAVED.exists():
        return measure_and_save()
    with open(SAVED, "rb") as f:
        saved = pickle.load(f)
    return saved["audit"], saved["random_pads"]


def main():
    if "--save" in sys.argv:
        measure_and_save()
        print("saved", SAVED)
        return
    rows = run_audit(N_SEEDS, verbose=True)
    for kind, numbers in summary(rows).items():
        print(f"\n== {kind}")
        for key, value in numbers.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
