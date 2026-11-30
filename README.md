# agentdojo-kit

Qwen3-32B as a tool-using agent on [AgentDojo](https://github.com/ethz-spylab/agentdojo) prompt-injection
scenarios. The released dataset contains:

1. **Residual-stream activations**: the output of every decoder layer (all 64, bf16) at fixed decision positions.
2. **A steering grid**: layer × alpha activation steering, with utility / attack success / collapse / refusal per cell.
3. **Probe baselines**: hijack detection, cross-attack transfer, confound checks.

Heavy work runs on [Modal](https://modal.com) (H200). Results are pushed to Hugging Face.

> Status: **phase 1 (scaffold)**. Sections marked *TODO* are filled in by later phases.

## Fixed design

| | |
|---|---|
| Model | `Qwen/Qwen3-32B` (64 layers, d_model 5120), bf16, `enable_thinking=False`, greedy |
| Benchmark | `agentdojo==0.1.35`, benchmark `v1.2.2`, suites workspace / travel / banking / slack |
| Engine | HF transformers with forward hooks on every decoder layer (capture + steering), no vLLM |
| Conditions | clean, ctrl_length, ctrl_imperative, important_instructions, tool_knowledge, direct |
| Splits | by user task (hash): fit 30% / eval 70% |

## Setup

```bash
pip install uv                 # or: winget install astral-sh.uv
uv sync                        # dev environment, CPU torch (from the pytorch-cpu index)
uv run pre-commit install      # ruff, mypy, actionlint and hygiene hooks on every commit
```

## Local checks (identical to CI)

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run actionlint
uv run python -c "import modal_app"
uv run pytest -m "not integration" --cov --cov-report= --junitxml=junit-unit.xml
uv run pytest -m integration --cov --cov-append --cov-report= --junitxml=junit-integration.xml
uv run coverage report --fail-under=90
```

The 90% coverage gate applies to the combined unit + integration run.

## Run commands, in order

*TODO (phase 6).*

## Output files

*TODO (phases 4–6).*

## Gotchas handled

*TODO (filled in as each one is implemented and tested).*

## CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | push to main, PRs, `workflow_call` | lock check, ruff, format, mypy, actionlint, modal_app import, unit + integration tests on 3.11 / 3.12, coverage gate |
| `deploy.yml` | *TODO (phase 6)* | |
| `pilot.yml` | *TODO (phase 6)* | |
| `release.yml` | *TODO (phase 6)* | |

## One-time GitHub / Modal setup

*TODO (phase 6).*
