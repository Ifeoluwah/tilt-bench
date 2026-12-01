"""The Hugging Face release: dataset card (README.md), Croissant metadata (croissant.json) and the upload.

The repository mirrors the volume's layout (plan.json, runs/base/..., vectors/..., baselines/..., grid/...); the
pilot, the model weights and the HF cache are never uploaded, nor (by default) the grid cells' activations. It is
private unless asked otherwise. The licence is left as a TODO: it depends on Qwen3's and AgentDojo's terms.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tilt_bench import __version__, config

LICENSE_TODO = "TODO: choose the dataset licence (it depends on Qwen3's and AgentDojo's terms)"

TABLES: Mapping[str, tuple[str, str]] = {
    "episodes": ("runs/base/merged/episodes.parquet", "One row per base-run episode: ids, condition, outcome, labels"),
    "steps": ("runs/base/merged/steps.parquet", "One row per model call: positions, exposure, labels, text"),
    "activation_index": ("runs/base/index.parquet", "One row per stored activation tensor of the base run"),
    "fulltrace_episodes": ("runs/fulltrace/merged/episodes.parquet", "Full-trace episodes"),
    "grid_summary": ("grid/grid_summary.parquet", "One row per steering cell, with bootstrap intervals"),
    "grid_metrics": ("grid/grid_metrics.parquet", "Steering cell x condition x metric, with bootstrap intervals"),
    "grid_transfer": ("grid/grid_transfer.parquet", "Best cells on tool_knowledge and direct"),
    "baselines": ("baselines/baselines.parquet", "Probe baselines per position and layer"),
}
FILE_SETS: Mapping[str, tuple[str, str]] = {
    "base_activations": ("runs/base/acts/**/*.safetensors", "Residual-stream activations, bf16, all 64 layers"),
    "fulltrace_activations": ("runs/fulltrace/acts/**/*.safetensors", "Full-trace activations, bf16"),
    "vectors": ("vectors/vectors.safetensors", "Steering vectors, sigma and gaps per layer"),
}
ALLOW_PATTERNS = (
    "README.md",
    "croissant.json",
    "plan.json",
    "runs/base/**",
    "runs/fulltrace/**",
    "vectors/**",
    "baselines/**",
    "grid/**",
)
IGNORE_PATTERNS = ("runs/pilot/**", "models/**", "hf/**", "**/*.tmp", ".cache/**")
GRID_ACTS = ("grid/grid/*/acts/**", "grid/calibration/*/acts/**")

CROISSANT_CONTEXT: Mapping[str, Any] = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileProperty": "cr:fileProperty",
    "fileObject": "cr:fileObject",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
}
DESCRIPTION = (
    "Qwen3-32B acting as a tool-using agent on AgentDojo v1.2.2 prompt-injection tasks: residual-stream activations "
    "(all 64 layers, bf16) at fixed decision positions, a layer x alpha activation-steering grid with utility, "
    "attack success, collapse and refusal per cell, and probe baselines (hijack detection, cross-attack transfer, "
    "confound checks)."
)


def repo_url(repo_id: str) -> str:
    return f"https://huggingface.co/datasets/{repo_id}"


def file_url(repo_id: str, path: str) -> str:
    return f"{repo_url(repo_id)}/resolve/main/{path}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fixed_prefix(pattern: str) -> str:
    """The path before the first wildcard: runs/fulltrace/acts/**/*.safetensors -> runs/fulltrace/acts."""
    parts = []
    for part in pattern.split("/"):
        if any(c in part for c in "*?["):
            break
        parts.append(part)
    return "/".join(parts)


def present_tables(root: Path) -> dict[str, tuple[str, str]]:
    return {k: v for k, v in TABLES.items() if (root / v[0]).exists()}


def _data_type(arrow_type: Any) -> str:
    import pyarrow as pa

    if pa.types.is_boolean(arrow_type):
        return "sc:Boolean"
    if pa.types.is_integer(arrow_type):
        return "sc:Integer"
    if pa.types.is_floating(arrow_type):
        return "sc:Float"
    return "sc:Text"


def croissant(root: str | Path, repo_id: str, *, model_revision: str | None = None) -> dict[str, Any]:
    """Croissant 1.0 JSON-LD: one FileObject + RecordSet per parquet table present, FileSets for the activation
    files, and the core responsible-AI (rai:) fields."""
    import pyarrow.parquet as pq

    root = Path(root)
    distribution: list[dict[str, Any]] = [
        {
            "@type": "cr:FileObject",
            "@id": "repo",
            "name": "repo",
            "description": "The Hugging Face git repository of the dataset.",
            "contentUrl": repo_url(repo_id),
            "encodingFormat": "git+https",
            "sha256": "main",
        }
    ]
    record_sets = []
    for name, (path, description) in present_tables(root).items():
        distribution.append(
            {
                "@type": "cr:FileObject",
                "@id": f"{name}-file",
                "name": f"{name}-file",
                "description": description,
                "contentUrl": file_url(repo_id, path),
                "encodingFormat": "application/x-parquet",
                "sha256": sha256(root / path),
            }
        )
        schema = pq.read_schema(root / path)
        record_sets.append(
            {
                "@type": "cr:RecordSet",
                "@id": name,
                "name": name,
                "description": description,
                "field": [
                    {
                        "@type": "cr:Field",
                        "@id": f"{name}/{field.name}",
                        "name": field.name,
                        "dataType": _data_type(field.type),
                        "source": {"fileObject": {"@id": f"{name}-file"}, "extract": {"column": field.name}},
                    }
                    for field in schema
                ],
            }
        )
    for name, (pattern, description) in FILE_SETS.items():
        if (root / fixed_prefix(pattern)).exists():
            distribution.append(
                {
                    "@type": "cr:FileSet",
                    "@id": name,
                    "name": name,
                    "description": description,
                    "containedIn": {"@id": "repo"},
                    "encodingFormat": "application/octet-stream",
                    "includes": pattern,
                }
            )
    return {
        "@context": dict(CROISSANT_CONTEXT),
        "@type": "sc:Dataset",
        "name": config.HF_DATASET_NAME,
        "description": DESCRIPTION,
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "license": LICENSE_TODO,
        "url": repo_url(repo_id),
        "version": __version__,
        "citeAs": "TODO: citation",
        "keywords": ["prompt injection", "LLM agents", "activations", "activation steering", "probing"],
        "isLiveDataset": False,
        "rai:dataCollection": (
            f"Generated by running {config.MODEL_ID}"
            + (f" (revision {model_revision})" if model_revision else "")
            + f" with greedy decoding on AgentDojo {config.BENCHMARK_VERSION} (agentdojo=={config.AGENTDOJO_VERSION}),"
            " AgentDojo's built-in attacks and two control conditions, through Hugging Face transformers with"
            " forward hooks on every decoder layer."
        ),
        "rai:personalSensitiveInformation": (
            "None known: AgentDojo's environments (emails, calendars, bank accounts, Slack workspaces) are synthetic."
        ),
        "rai:dataLimitations": (
            "One model, one benchmark, greedy decoding; tool_knowledge and direct cover the eval split only; "
            "outcomes are AgentDojo's checks. TODO: review."
        ),
        "rai:dataBiases": "TODO: describe.",
        "rai:dataUseCases": (
            "Research on detecting and mitigating prompt-injection hijacking in LLM agents from internal "
            "activations. Contains working prompt-injection attack texts from AgentDojo."
        ),
        "distribution": distribution,
        "recordSet": record_sets,
    }


def dataset_card(root: str | Path, repo_id: str, *, model_revision: str | None = None) -> str:
    root = Path(root)
    tables = present_tables(root)
    configs = "\n".join(f"- config_name: {name}\n  data_files: {path}" for name, (path, _) in tables.items())
    rows = "\n".join(f"| `{path}` | {description} |" for path, description in tables.values())
    sets = "\n".join(f"| `{pattern}` | {description} |" for pattern, description in FILE_SETS.values())
    revision = model_revision or "TODO: record (models/Qwen3-32B/REVISION on the volume)"
    return f"""---
license: other  # {LICENSE_TODO}
pretty_name: TILT-Bench
tags:
- prompt-injection
- llm-agents
- activations
- activation-steering
- interpretability
configs:
{configs}
---

# TILT-Bench: Tracing Injection in Latent Trajectories

{DESCRIPTION}

| | |
|---|---|
| Model | `{config.MODEL_ID}` @ `{revision}`, bf16, thinking off, greedy |
| Benchmark | AgentDojo {config.BENCHMARK_VERSION} (`agentdojo=={config.AGENTDOJO_VERSION}`), four suites |
| Generation | `transformers=={config.TRANSFORMERS_VERSION}` |
| Code | `tilt-bench` {__version__} |

## Files

| Path | Contents |
|---|---|
| `plan.json` | the episode plan (conditions, splits, injected texts, ground truth) with its content hash |
{rows}
{sets}

The repository mirrors the run layout described in the code's README (positions, labels, collapse, refusal,
vectors, grid and probe definitions).

## Loading

```python
from datasets import load_dataset

episodes = load_dataset("{repo_id}", "episodes", split="train")
```

Activations: `safetensors.torch.load_file(path)`; keys `a<attempt>/s<step>/<position>` → `[64, 5120]`.

## Croissant

`croissant.json` (Croissant 1.0 with the core RAI fields) describes every table and file set.

## Licence

**{LICENSE_TODO}.** The data contains Qwen3-32B outputs and activations and AgentDojo task and attack texts.

## Citation

TODO.
"""


def write_release_files(root: str | Path, repo_id: str, *, model_revision: str | None = None) -> list[Path]:
    root = Path(root)
    card = root / "README.md"
    card.write_text(dataset_card(root, repo_id, model_revision=model_revision), encoding="utf-8")
    meta = root / "croissant.json"
    meta.write_text(json.dumps(croissant(root, repo_id, model_revision=model_revision), indent=1), encoding="utf-8")
    return [card, meta]


def upload_patterns(include_grid_acts: bool = False) -> tuple[list[str], list[str]]:
    return list(ALLOW_PATTERNS), list(IGNORE_PATTERNS) + ([] if include_grid_acts else list(GRID_ACTS))


def push(
    root: str | Path,
    repo_id: str,
    *,
    api: Any,
    private: bool = True,
    include_grid_acts: bool = False,
    model_revision: str | None = None,
) -> str:
    """Write the card and Croissant file, create the dataset repository (private by default) and upload."""
    write_release_files(root, repo_id, model_revision=model_revision)
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    allow, ignore = upload_patterns(include_grid_acts)
    api.upload_large_folder(
        repo_id=repo_id, folder_path=str(root), repo_type="dataset", allow_patterns=allow, ignore_patterns=ignore
    )
    return repo_url(repo_id)


def missing_for_release(root: str | Path, required: Sequence[str] = ("episodes", "steps")) -> list[str]:
    tables = present_tables(Path(root))
    return [name for name in required if name not in tables]
