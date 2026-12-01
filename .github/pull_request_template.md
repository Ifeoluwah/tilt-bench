## What changes

<!-- One or two sentences. -->

## Does this change the dataset?

- [ ] **No**: the plan, prompts, generation, positions, labels, vectors, grid and probes are unchanged.
- [ ] **Yes**: explain what changes and whether existing runs must be redone. Anything in `tilt_bench/config.py`
      marked *dataset-defining*, the plan (`PLAN_VERSION`), `uv.lock` versions of agentdojo / transformers / torch,
      the chat template or the engine counts as yes.

## Checks

- [ ] `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`
- [ ] unit and integration tests pass, coverage ≥ 90%
- [ ] README updated if behaviour or outputs changed
