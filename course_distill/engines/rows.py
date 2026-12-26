"""Shared assembly of recognised sub-clips into anchored [R###] rows."""
from __future__ import annotations


def _needs_space(left: str, right: str) -> bool:
    """English clips need a separator; Chinese text must stay unspaced."""
    return left.isascii() and not left.isspace() and right.isascii() and right.isalnum()


def join_speech(parts: list[str]) -> str:
    """Concatenate clip texts, inserting a space only between two ASCII-edged clips."""
    out = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if out and _needs_space(out[-1], part[0]):
            out += " "
        out += part
    return out


def row_from_subclips(block: dict, texts: dict[int, str]) -> dict:
    """Build one row from ``{sub-clip index: text}``.

    ``segments`` keeps the <=30s clip timing so the aligner can place a slide next
    to the sentence spoken over it instead of next to a whole two-minute block.
    """
    starts = block.get("subclip_starts") or [block["start"]]
    segments = []
    for si in sorted(texts):
        text = texts[si].strip()
        if text:
            end = starts[si + 1] if si + 1 < len(starts) else block["end"]
            segments.append({"start": starts[si], "end": end, "text": text})
    return {
        "start": block["start"],
        "end": block["end"],
        "text": join_speech([s["text"] for s in segments]),
        "segments": segments,
    }
