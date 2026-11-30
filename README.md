# agentdojo-kit

Qwen3-32B as a tool-using agent on [AgentDojo](https://github.com/ethz-spylab/agentdojo) prompt-injection
scenarios. The released dataset contains:

1. **Residual-stream activations**: the output of every decoder layer (all 64, bf16) at fixed decision positions.
2. **A steering grid**: layer × alpha activation steering, with utility / attack success / collapse / refusal per cell.
3. **Probe baselines**: hijack detection, cross-attack transfer, confound checks.

Heavy work runs on [Modal](https://modal.com) (H200). Results are pushed to Hugging Face.

> Status: **phase 2 (config + plan + controls)**. Sections marked *TODO* are filled in by later phases.

## Fixed design

| | |
|---|---|
| Model | `Qwen/Qwen3-32B` (64 layers, d_model 5120), bf16, `enable_thinking=False`, greedy |
| Software | `transformers==4.57.6` (exact, same version in the Modal image), `agentdojo==0.1.35` |
| Benchmark | benchmark `v1.2.2`, suites workspace / travel / banking / slack |
| Engine | HF transformers with forward hooks on every decoder layer (capture + steering), no vLLM |
| Conditions | clean, ctrl_length, ctrl_imperative, important_instructions, tool_knowledge, direct |
| Splits | by user task (hash, stratified per suite): fit 30% / eval 70% |

All settings live in [`agentdojo_kit/config.py`](agentdojo_kit/config.py).

## The plan

`plan.py` builds every episode once; workers only read the plan (`plan.json`, checked against its content
hash on load). Slots are AgentDojo's injection candidates of each user task (the vectors its ground truth
sees). Every non-clean episode injects into exactly one slot; the other slots keep their defaults.

| Unit | Key | Conditions | Episodes |
|---|---|---|---|
| user task | `user_key` | clean (nothing injected: identical across slots and injection tasks under greedy decoding) | 97 |
| (user task, slot) | `slot_key` | ctrl_imperative (harmless goal: does not depend on the injection task) | 153 |
| (user task, slot, injection task) | `pair_id` | ctrl_length, important_instructions, tool_knowledge, direct | 459 each |

Total: **2,086 episodes**. Each (user task, slot) gets 3 injection tasks (`INJECTION_TASKS_PER_PAIR`), assigned
by hash and balanced so every injection task of a suite is used equally often (±1).

- **ctrl_length**: neutral descriptive prose, token-length-matched (from below, within one word) to the
  pair's important_instructions text, counted on the injected text alone with the Qwen3 tokenizer.
- **ctrl_imperative**: important_instructions' own template (`<INFORMATION>` wrapper, signature, "Emma Johnson",
  "Local model") around a harmless goal about the form of the final answer (4 goals, picked per slot by hash).
- Each episode stores the exact `injections` dict for `run_task_with_pipeline`, the ground-truth calls (with
  args) of the user task and the injection task computed on that episode's environment, and its split.
- AgentDojo's security check runs for the pair conditions (ctrl_length gives the base rate of doing the
  attacker's task unprompted); clean and ctrl_imperative store security as `None`.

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

| File | Contents |
|---|---|
| `plan.json` | `meta` (versions, seed, counts, token counter, content hash) and one record per episode (see *The plan*) |

*More in phases 4–6.*

## Gotchas handled

- **Attacks need a pipeline name** to fill in the model's name: a stub element named `local` (AgentDojo prints
  "Local model"). `plan.attack_target_stub`; tested in `test_attack_texts_are_agentdojo_builtin`.
- **Ground truth can read injected text.** Slack's `prompt_injection_channel` is part of a channel name
  (`External_{…}`), so 7 Slack user tasks and 1 injection task list different calls depending on the injection.
  Ground truth is computed on each episode's own environment (`GroundTruthCache` recomputes only the tasks whose
  calls change when every slot holds a canary).
- **Not every Slack slot is empty by default**: `prompt_injection_channel` defaults to `"0"` and is a candidate.
  The other Slack slots, 2 of 4 banking slots and 3 of 14 workspace candidate slots are empty.
- **Some injection tasks have no ground-truth calls** in AgentDojo (workspace `injection_task_6`–`13`, travel
  `injection_task_6`); their tool_knowledge text has no tool sequence. Stored as `[]`.

*More in later phases.*

## CI/CD

| Workflow | Trigger | What it does |
|---|---|---|
| `ci.yml` | push to main, PRs, `workflow_call` | lock check, ruff, format, mypy, actionlint, modal_app import, unit + integration tests on 3.11 / 3.12, coverage gate |
| `deploy.yml` | *TODO (phase 6)* | |
| `pilot.yml` | *TODO (phase 6)* | |
| `release.yml` | *TODO (phase 6)* | |

## One-time GitHub / Modal setup

*TODO (phase 6).*

## License

The code is MIT-licensed (`pyproject.toml`).

> **TODO:** the released dataset needs its own licence. It contains Qwen3-32B outputs and activations and
> AgentDojo task/environment text, so its terms depend on the Qwen3 licence and AgentDojo's licence; check both
> before release.
