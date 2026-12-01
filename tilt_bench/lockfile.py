"""The Modal image's requirements, derived from uv.lock (standard library only: it runs in the image build and on a
laptop that has nothing but `modal`).

The image build copies pyproject.toml + uv.lock, runs `uv export` with EXPORT_ARGS, passes the result through
`image_requirements` and installs it. The only change: the lock pins the CPU build of torch (`2.15.0+cpu`, from
the pytorch-cpu index used for development and CI); the image installs the same version without the local label
(`2.15.0`), which on Linux x86-64 is PyPI's CUDA build. Everything else is installed exactly as locked. CUDA
torch's own nvidia-* runtime wheels are not in the lock (the lock resolves the CPU build) and come with it.

    python -m tilt_bench.lockfile export.txt > requirements.txt
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

UV_VERSION = "0.13.10"  # the uv that runs `uv export` inside the image build
EXPORT_ARGS = ("export", "--frozen", "--no-dev", "--no-hashes", "--no-emit-project", "--no-header")
CPU_LOCAL_LABEL = re.compile(r"\+cpu\b")
REQUIREMENT = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;]+)\s*(?:;\s*(?P<marker>.+))?$")


def parse_export(text: str) -> list[tuple[str, str, str | None]]:
    """(name, version, marker) for every requirement line of `uv export` output (comments, indented `# via` lines
    and option lines are skipped)."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "-")):
            continue
        m = REQUIREMENT.match(line)
        if not m:
            raise ValueError(f"unexpected line in uv export output: {line!r}")
        out.append((m["name"].lower(), m["version"], m["marker"]))
    return out


def image_requirements(export_text: str) -> str:
    """requirements.txt for the image: the export with the CPU local label dropped (torch 2.15.0+cpu -> 2.15.0)."""
    lines = []
    for name, version, marker in parse_export(export_text):
        version = CPU_LOCAL_LABEL.sub("", version)
        lines.append(f"{name}=={version}" + (f" ; {marker}" if marker else ""))
    return "\n".join(lines) + "\n"


def locked_versions(lock_path: str | Path) -> dict[str, list[str]]:
    """package name -> every version in uv.lock (a package can appear more than once, e.g. torch per platform)."""
    lock = tomllib.loads(Path(lock_path).read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for pkg in lock["package"]:
        out.setdefault(pkg["name"].lower(), []).append(pkg["version"])
    return out


def build_commands(workdir: str = "/build") -> list[str]:
    """The image build: export the lock, derive the requirements, install them into the system Python."""
    export = " ".join(EXPORT_ARGS)
    return [
        f"cd {workdir} && uv {export} -o export.txt",
        f"cd {workdir} && python lockfile.py export.txt > requirements.txt && cat requirements.txt",
        f"cd {workdir} && uv pip install --system --no-cache -r requirements.txt",
    ]


def main(argv: list[str]) -> None:
    sys.stdout.write(image_requirements(Path(argv[1]).read_text(encoding="utf-8")))


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv)
