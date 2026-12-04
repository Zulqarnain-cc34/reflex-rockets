"""Real flights the lessons share, so every lesson shows the same rockets."""
from dataclasses import dataclass

import numpy as np

from reflex_rockets import Population
from reflex_rockets.config import HIT


@dataclass
class FirstHit:
    plan: np.ndarray          # (N_FRAMES, 4) the flight plan of the first rocket that hit
    generation: int           # the generation it flew in (0 = the random start)
    hits_in_generation: int   # how many rockets hit in that generation


def first_hit(cfg, seed=0, max_generations=300):
    """Run the GA until a rocket hits the target."""
    population = Population(cfg, seed=seed)
    for generation in range(max_generations):
        flown = population.thrust_schedules.copy()       # the plans of this generation, before learning
        result, _stats = population.step()
        hits = np.flatnonzero(result.status == HIT)
        if len(hits):
            return FirstHit(flown[hits[0]].astype(np.float64), generation, len(hits))
    raise RuntimeError(f"no hit in {max_generations} generations")


def find_hitting_plan(cfg, seed=0, max_generations=300):
    """The flight plan of the first rocket that hit the target (N_FRAMES, 4)."""
    return first_hit(cfg, seed, max_generations).plan
