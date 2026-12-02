# AGENTS.md

Instructions for anyone (person or coding agent) changing this repository.

## Invariants

1. **Designs see the photo and the seller's category, never the truth.** True masks, thin parts and shadows in
   `cutouts.world.catalog.Photo` are for training and scoring only.
2. **Decisions are priced.** Escalation to an external API follows `cutouts.model.quality.escalation_threshold`, derived
   from the API price and the cost of a rejected listing in config. Do not tune it on results.
3. **The quality estimator never sees the photos it is scored on.** It trains on the estimator seed only.
4. **Every tunable lives in `config/`.** No magic numbers in code.
5. **Same luck for every design.** Randomness comes from `cutouts.core.rng.rng(*keys)`; simulated API errors are keyed
   by seed, API and photo, so every design meets the same API behaviour.
6. **Held-out seeds run once.** `cutouts heldout` refuses to run when `results/heldout.lock.json` exists; changing
   `config/` after the lock fails CI. Tune on dev seeds only.
7. **Reports are generated.** Never edit the README between the results markers or `ui/public/snapshot.json` by hand.
8. **Models match their config.** `models/*.pt` are reused only while `models/models.json` carries the current training
   hash; changing world, model or engine config retrains them.

## Commands

```bash
pip install -e ".[dev]"
ruff check src tests scripts && ruff format --check src tests scripts
mypy
pytest -q
cutouts dev | cutouts heldout | cutouts report | cutouts snapshot | cutouts serve
python scripts/lock.py --check
cd ui && npm ci && npm test && npm run build
```

## Conventions

- Python 3.12+, typed, `mypy` clean, `ruff` formatted (line length 140).
- New design or ablation: add it to `DESIGNS` in `src/cutouts/lab/designs.py`, label it in `src/cutouts/lab/report.py`,
  and assert in `tests/test_model_and_designs.py` the metric it should move.
- Clients take an `httpx` transport; tests use `httpx.MockTransport`; no test touches the network.
- UI: feature folders under `ui/src/features`, tokens in `ui/src/theme/theme.css`, loading, error and empty states on
  every view, Framer Motion only for the one entrance and for changes the user causes; respect reduced motion.
