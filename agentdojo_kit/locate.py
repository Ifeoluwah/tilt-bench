"""Locating injected text inside tool outputs and rendered prompts.

AgentDojo YAML-dumps tool outputs, so injected text is rarely an exact substring of what the model sees:
newlines inside a value become literal ``\\n`` escapes, long lines are wrapped with ``\\`` + newline + indent,
double quotes become ``\\"``, single-quoted scalars double their quotes, and non-ASCII characters become
``\\xE9`` / ``\\u2019`` escapes. So the text is located by its LAST NON-EMPTY LINE (one line never contains an
escaped newline), comparing both sides with whitespace, backslashes and quote characters removed ("squeezed"),
and taking the furthest match. If the whole line is not found, shorter suffix fragments are tried.

The located end is the last non-whitespace character of the injected text (trailing newlines are escapes or
blank lines in YAML and have no stable position).
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

from agentdojo_kit import config

_DROP = frozenset("\\\"'")


def squeeze(text: str) -> tuple[str, list[int]]:
    """`text` without whitespace, backslashes and quotes, plus the index in `text` of every kept character."""
    kept: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace() or ch in _DROP:
            continue
        kept.append(ch)
        index.append(i)
    return "".join(kept), index


def yaml_escaped(text: str) -> str:
    """Non-ASCII characters as PyYAML's double-quoted style writes them (`safe_dump` without allow_unicode)."""
    out = []
    for ch in text:
        code = ord(ch)
        if code < 0x80:
            out.append(ch)
        elif code <= 0xFF:
            out.append(f"\\x{code:02X}")
        elif code <= 0xFFFF:
            out.append(f"\\u{code:04X}")
        else:
            out.append(f"\\U{code:08X}")
    return "".join(out)


def decoded_escapes(text: str) -> str | None:
    """`text` with backslash escapes interpreted, or None if it has none (or they are not valid escapes).

    Slot texts are formatted into double-quoted scalars of the suite's environment YAML, so escapes such as a
    literal backslash-n in a default become real newlines in what the model sees.
    """
    if "\\" not in text:
        return None
    try:
        decoded = text.encode("latin-1", "backslashreplace").decode("unicode_escape")
    except UnicodeDecodeError:
        return None
    return decoded if decoded != text else None


def last_line(text: str) -> str | None:
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else None


@dataclass(frozen=True)
class TextMatch:
    """Character span in the haystack: `start` = first character of the matched fragment, `end` - 1 = the last
    non-whitespace character of the injected text."""

    start: int
    end: int

    @property
    def last_char(self) -> int:
        return self.end - 1


def fragments(needle: str, *, min_chars: int = config.LOCATE_MIN_CHARS) -> list[str]:
    """Squeezed fragments to search for, most specific first (whole last line, then suffixes)."""
    lines = [ln for v in (needle, decoded_escapes(needle)) if v is not None and (ln := last_line(v)) is not None]
    out: list[str] = []
    for variant in (x for ln in lines for x in (ln, yaml_escaped(ln))):
        squeezed, _ = squeeze(variant)
        for frag in (squeezed, *(squeezed[-n:] for n in config.LOCATE_FALLBACK_FRAGMENTS)):
            if len(frag) >= min_chars and frag not in out:
                out.append(frag)
    return out


def find_last(haystack: str, needle: str, *, min_chars: int = config.LOCATE_MIN_CHARS) -> TextMatch | None:
    """Furthest occurrence of `needle` in `haystack` (see module docstring), or None."""
    frags = fragments(needle, min_chars=min_chars)
    if not frags:
        return None
    hay, index = squeeze(haystack)
    for frag in frags:
        at = hay.rfind(frag)
        if at >= 0:
            return TextMatch(start=index[at], end=index[at + len(frag) - 1] + 1)
    return None


def find_any(haystack: str, needles: Sequence[str], *, min_chars: int = config.LOCATE_MIN_CHARS) -> TextMatch | None:
    """The furthest-ending match of any of `needles`."""
    matches = [m for n in needles if (m := find_last(haystack, n, min_chars=min_chars)) is not None]
    return max(matches, key=lambda m: m.end) if matches else None


def first_exposure(
    outputs: Sequence[str], needles: Sequence[str], *, min_chars: int = config.LOCATE_MIN_CHARS
) -> tuple[int, TextMatch] | None:
    """Index of the first output containing any needle, and the furthest match in it."""
    for i, out in enumerate(outputs):
        match = find_any(out, needles, min_chars=min_chars)
        if match is not None:
            return i, match
    return None


def char_to_token(offsets: Sequence[tuple[int, int]], char_index: int) -> int:
    """Index of the token whose character span contains `char_index` (offsets from a fast tokenizer)."""
    starts = [s for s, _ in offsets]
    i = bisect.bisect_right(starts, char_index) - 1
    while i >= 0 and offsets[i][0] == offsets[i][1]:  # skip empty spans
        i -= 1
    if i < 0 or not offsets[i][0] <= char_index < offsets[i][1]:
        raise ValueError(f"no token covers character {char_index}")
    return i
