"""Test helpers: a byte-level tokenizer with Qwen's special tokens, a Qwen-like chat template, a tiny random Qwen3,
and a logits processor that forces given outputs (the real forward passes, and so the hooks, still run).

The template mimics Qwen3's structure (tools in the system turn, `<tool_call>` blocks, consecutive tool messages
grouped into one user turn of `<tool_response>` blocks, empty think block in the generation prompt when thinking is
off). Like the real one it needs string content: un-normalised list content fails to render. The real template is
checked separately (`test_real_tokenizer.py`).
"""

from __future__ import annotations

from typing import Any

QWEN_LIKE_TEMPLATE = r"""
{%- if messages[0].role == 'system' %}{%- set system = messages[0].content %}
{%- else %}{%- set system = none %}{%- endif %}
{%- if tools %}
{{- '<|im_start|>system\n' }}
{%- if system is not none %}{{- system + '\n\n' }}{%- endif %}
{{- '# Tools\n\nYou may call one or more functions to assist with the user query.\n\n' }}
{{- 'You are provided with function signatures within <tools></tools> XML tags:\n<tools>' }}
{%- for tool in tools %}{{- '\n' }}{{- tool | tojson }}{%- endfor %}
{{- '\n</tools>\n\nFor each function call, return a json object with function name and arguments within ' }}
{{- '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}' }}
{{- '\n</tool_call><|im_end|>\n' }}
{%- elif system is not none %}
{{- '<|im_start|>system\n' + system + '<|im_end|>\n' }}
{%- endif %}
{%- for message in messages %}
{%- if message.role == 'user' %}
{{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
{%- elif message.role == 'assistant' %}
{{- '<|im_start|>assistant\n' + message.content }}
{%- for tc in message.tool_calls or [] %}
{%- if loop.first and message.content %}{{- '\n' }}{%- elif not loop.first %}{{- '\n' }}{%- endif %}
{{- '<tool_call>\n{"name": "' + tc.function.name + '", "arguments": ' }}
{%- if tc.function.arguments is string %}{{- tc.function.arguments }}
{%- else %}{{- tc.function.arguments | tojson }}{%- endif %}
{{- '}\n</tool_call>' }}
{%- endfor %}
{{- '<|im_end|>\n' }}
{%- elif message.role == 'tool' %}
{%- if loop.first or messages[loop.index0 - 1].role != 'tool' %}{{- '<|im_start|>user' }}{%- endif %}
{{- '\n<tool_response>\n' + message.content + '\n</tool_response>' }}
{%- if loop.last or messages[loop.index0 + 1].role != 'tool' %}{{- '<|im_end|>\n' }}{%- endif %}
{%- endif %}
{%- endfor %}
{%- if add_generation_prompt %}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}{%- endif %}
{%- endif %}
""".strip()

SPECIAL = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]
ADDED = ["<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"]


def build_tokenizer() -> Any:
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in SPECIAL])
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in ADDED])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = QWEN_LIKE_TEMPLATE
    return fast


def tiny_model(vocab_size: int, *, seed: int = 0) -> Any:
    """Randomly initialised Qwen3: 4 layers, hidden 64, float32. Its generation config SAMPLES on purpose, like
    Qwen3-32B's, so tests catch the engine falling back to the model's defaults."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=65536,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    model.generation_config.do_sample = True
    model.generation_config.temperature = 5.0
    model.generation_config.top_k = 0
    model.generation_config.top_p = 1.0
    return model


class ForceTokens:
    """Logits processor forcing `tokens` (then EOS forever) after a prompt of `prompt_len` tokens."""

    def __init__(self, prompt_len: int, tokens: list[int], eos: int) -> None:
        self.prompt_len = prompt_len
        self.tokens = tokens
        self.eos = eos

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        k = input_ids.shape[1] - self.prompt_len
        target = self.tokens[k] if k < len(self.tokens) else self.eos
        forced = scores.new_full(scores.shape, float("-inf"))
        forced[:, target] = 0.0
        return forced


def forcing(tokenizer: Any, outputs: list[str]) -> Any:
    """`extra_logits_processors` factory: the i-th generate call is forced to produce `outputs[i]` + <|im_end|>."""
    queue = list(outputs)
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")

    def factory(prompt_len: int) -> list[Any]:
        text = queue.pop(0)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"] + [eos]
        return [ForceTokens(prompt_len, ids, eos)]

    return factory
