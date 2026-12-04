"""A tiny closed-loop flight, for the lesson pictures only (not part of the package).

`fly_with_rule` repeats the physics of reflex_rockets/physics.py step for step, but asks a
rule for the thrust every frame instead of reading a flight plan. `check_same_physics`
proves it gives the same flight as the real engine when the rule just replays a plan.
"""
import math

import numpy as np

from reflex_rockets.config import (CRASHED, FLYING, HEIGHT, INV_MASS, MAX_THRUST, N_FRAMES,
                                   ROCKET_SIZE, THRUSTER_X, TORQUE_SCALE, WIDTH)
from reflex_rockets.physics import fly


def _touches(x, y, obstacles):
    h = ROCKET_SIZE / 2
    if x - h < 0 or x + h > WIDTH or y - h < 0 or y + h > HEIGHT:
        return True
    return any(x + h > ox and x - h < ox + ow and y + h > oy and y - h < oy + oh
               for ox, oy, ow, oh in obstacles)


def fly_with_rule(rule, cfg, start, kick=None, thrust_log=None):
    """Fly one rocket; rule(t, senses) -> 4 thrusts. Returns (path (frames, 2), angles, status).

    kick:       (frame, dvx, dvy): a sudden push added to the speed at that frame (a gust of wind)
    thrust_log: a list; if given, the 4 thrusts used on every frame are appended to it
    """
    x, y = start
    vx = vy = omega = 0.0
    theta = math.radians(cfg.start_angle)
    path, angles = [], []
    status = FLYING
    for t in range(N_FRAMES):
        if _touches(x, y, cfg.obstacles):
            status = CRASHED
            break
        if kick is not None and t == kick[0]:
            vx, vy = vx + kick[1], vy + kick[2]
        senses = dict(x=x, y=y, vx=vx, vy=vy, theta=theta, omega=omega)
        thrust = np.clip(rule(t, senses), 0.0, MAX_THRUST - 1e-9)
        if thrust_log is not None:
            thrust_log.append(thrust)
        torque = sum(tk * xk for tk, xk in zip(thrust, THRUSTER_X))
        omega_new = omega * (1 - cfg.angular_drag) + INV_MASS * TORQUE_SCALE * torque
        theta += (omega + omega_new) / 2
        omega = omega_new
        push = INV_MASS * thrust.sum()
        vx_new = vx * (1 - cfg.drag) - push * math.sin(theta)
        vy_new = vy * (1 - cfg.drag) + push * math.cos(theta) - cfg.gravity
        x, y = x + (vx + vx_new) / 2, y + (vy + vy_new) / 2
        vx, vy = vx_new, vy_new
        path.append((x, y))
        angles.append(theta)
    return np.array(path), np.array(angles), status


def replay(thrust_schedule):
    """The open-loop 'rule': ignore the senses, read the plan."""
    return lambda t, senses: thrust_schedule[t]


def check_same_physics(thrust_schedule, cfg, start):
    """Max position difference between this copy and the real engine (should be ~0).

    Only the frames before the real rocket stops are compared: this copy has no target, so it
    keeps flying after a hit.
    """
    mine, _, _ = fly_with_rule(replay(thrust_schedule), cfg, start)
    real = fly(thrust_schedule[None].astype(np.float64), cfg, start=start, record=True, engine="numpy")
    n = min(len(mine), int(real.end_frame[0]))
    return float(np.abs(mine[:n] - real.path[0, :n]).max())


def hover_rule(goal):
    """A hand-written feedback rule: hold the rocket at `goal` (x, y).

    Three small corrections, each from what the rocket senses right now:
      height  -> total push  (too low or falling: push harder)
      x       -> lean angle  (right of the goal: lean left, so the push carries it left)
      angle   -> left/right thrusters (turn toward the wanted lean, damp the spin)
    """
    goal_x, goal_y = goal

    def rule(t, s):
        want_lean = np.clip(0.004 * (s["x"] - goal_x) + 0.5 * s["vx"], -0.35, 0.35)
        total = np.clip(0.12 + 0.002 * (goal_y - s["y"]) - 0.25 * s["vy"], 0.0, 0.39)
        turn = np.clip(-6.0 * (s["theta"] - want_lean) - 60.0 * s["omega"], -1.0, 1.0)   # + = turn left
        right, left = total / 4 * (1 + turn), total / 4 * (1 - turn)                      # T1 T2 | T3 T4
        return np.array([right, right, left, left])

    return rule


def blinded(rule, **fixed):
    """The same rule, but some senses always read a fixed value (the rule can't see them change).

    blinded(rule, omega=0.0) is the rule flown without a spin sensor.
    """
    return lambda t, senses: rule(t, {**senses, **fixed})
