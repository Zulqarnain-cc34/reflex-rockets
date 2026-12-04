# Rockets that react: research notes (December 2026)

Goal of the `controller` branch: replace the fixed flight plan (1300 x 4 thrust values played
back blindly) with a small controller that reads the rocket's state every frame and decides
the thrust. Then measure whether it finds more kinds of flight on the behaviour map.

Baseline to beat (flight plans, MAP-Elites, seed 0, 200,000 flights): **391 of 2,640 kinds
(14.8%)**, no rocket turning more than about one full circle.

## What the recent papers do

| Paper | Year | Idea | Useful for us? |
|---|---|---|---|
| [Uncertain Quality-Diversity](https://arxiv.org/abs/2302.00463) | 2023 | Notes that quality-diversity work has moved to evolving closed-loop neural controllers | Confirms the direction: closed-loop controllers are the standard now |
| [Active Guidance for a Finless Rocket Using Neuroevolution](https://www.cs.york.ac.uk/rts/docs/GECCO_2003/papers/2724/27242084.pdf) (Gomez & Miikkulainen) | 2003 | Small neural net reads the rocket's state, outputs a throttle per engine; evolved, not trained | Closest match to our rocket: shows a tiny net is enough |
| [AutoQD](https://arxiv.org/abs/2506.05634) (Hedayatian & Nikolaidis, ICLR 2026) | 2025/26 | Behaviour descriptors learned automatically from where the agent goes (random Fourier features of visited states), fed to CMA-MAE | Later step: replaces our four hand-picked measures |
| [Dominated Novelty Search](https://arxiv.org/abs/2502.00593) (Bahlous-Boldi, Cully et al.) | 2025 | No grid: each solution scores by distance to better neighbours; drop-in replacement for the MAP-Elites grid | Later step: no fixed bins, works with learned descriptors |
| [Discount Model Search](https://arxiv.org/abs/2601.01082) (ICLR 2026) | 2026 | Quality-diversity in high-dimensional behaviour spaces | Only if we describe flights by whole trajectories |
| [Behavioral Foundation Models for QD](https://arxiv.org/abs/2609.35615) (Bendib, Perrin-Gilbert, Sigaud, NeurIPS 2026) | 2026 | Search inside the latent space of a pre-trained behaviour model instead of raw parameters | Too heavy for now: needs a pre-trained model |
| [Repulsive Population Policy Gradients](https://arxiv.org/abs/2610.36425) (Nikolaidis group) | 2026 | Diverse population trained with PPO plus a repulsion reward | Gradient-based alternative; we evolve instead |
| [DEI](https://arxiv.org/abs/2605.27130), [QD-Rec](https://arxiv.org/abs/2610.23470), QD-LLM | 2026 | Quality-diversity with LLMs as the mutation or generator | Not relevant to rocket control |

## What Reflex Rockets already has

- MAP-Elites with a 4-D grid of hand-picked descriptors (`reflex_rockets/qd.py`)
- Novelty in parent selection for the GA (`fitness.novelty`)
- Very fast batched evaluation with Numba (about 5,000 full flights a second), the same kind
  of speed the recent papers get from GPUs
- Crossover, block and point mutation; exact reproducibility; save and resume
- Tests that check both physics engines agree

## What is missing (the gap)

1. **A closed-loop controller.** Every paper above evolves policies that react to state. Ours
   cannot react at all. This is the main gap.
2. **Learned descriptors** (AutoQD, AURORA) instead of four hand-picked ones.
3. **A grid-free archive** (Dominated Novelty Search).
4. **Stronger emitters** (CMA-ME / CMA-MAE) instead of only random crossover and mutation.

## Plan for the branch

1. Controller: a tiny neural net, about 8 inputs (sin and cos of angle, spin, vx, vy,
   height, x, distance to the obstacle), 1 hidden layer of 8 to 16, 4 outputs (thrusters).
   The genome becomes the net's weights (a few hundred numbers instead of 5,200).
   Runs inside the Numba physics loop.
2. Plug it into the existing GA and MapElites unchanged: only the genome and `fly()` change.
3. Measure: behaviour-map coverage at the same 200,000 flights versus the baseline above,
   and draw the same picture side by side.
4. Then, if it helps: Dominated Novelty Search and AutoQD-style descriptors.
