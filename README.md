# Reflex Rockets

Rockets that **react**. Each rocket gets a small controller that reads what it senses every
frame (its angle, spin, speed, height and how far the wall is) and decides how hard to fire
its four thrusters. Evolution and MAP-Elites then look for as many different *kinds* of
flight as possible: spinning, hovering, climbing, looping, landing.

Reflex Rockets grows out of [Smart Rockets](https://github.com/Zulqarnain-cc34/Smart_Rockets)
v1.0.0, where each rocket only played back a fixed list of thrust commands and could not
respond to anything. That version found 391 of 2,640 kinds of flight in 200,000 flights and
no rocket ever spun. The question here: does a rocket that can react find more?

## Status

Starting point: the Smart Rockets physics, genetic algorithm, MAP-Elites explorer and tests,
renamed. The plan and the research behind it are in
[`docs/RESEARCH_CONTROLLER.md`](docs/RESEARCH_CONTROLLER.md).

1. [ ] Controller: a tiny neural net inside the Numba physics loop
2. [ ] Evolve controller weights with the existing GA and MAP-Elites
3. [ ] Compare the behaviour map with Smart Rockets at the same number of flights

## Getting started

```sh
pip install -e ".[dev]"
reflex-rockets            # window; --headless, --help for more
pytest
```

## License

MIT. See [LICENSE](LICENSE).
