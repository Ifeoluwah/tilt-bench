"""Adapters: the only places that know a specific benchmark or model.

- `agentdojo`: the AgentDojo benchmark (suites, attacks, ground truth, its OpenAI-style pipeline).
- `qwen3`: the Qwen3 model family (chat template, end-of-turn token, tool-call parsing).

v1 implements exactly these two; the rest of the package goes through them.
"""
