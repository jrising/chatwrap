from __future__ import annotations

import re
from typing import Any, Mapping

from .types import AnswerCitation

_CITE = re.compile(r"\[\[(S\d+)\]\]")
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_CODE_SPAN = re.compile(r"`[^`\n]*`")

def _strip_markdown_code(text: str) -> str:
    text = _CODE_FENCE.sub("", text)
    text = _CODE_SPAN.sub("", text)
    return text

def build_citation_evidence_brief(
    rows: list[dict[str, Any]],
    *,
    max_items: int = 30,
    max_sources_per_item: int = 3,
    max_chars: int = 30_000,
) -> tuple[str, dict[str, AnswerCitation]]:
    citations: dict[str, AnswerCitation] = {}
    lines: list[str] = []
    counter = 1

    for i, row in enumerate(rows[:max_items], start=1):
        query = row.get("query")
        summary = row.get("summary") or ""

        lines.append(f"### Evidence item {i}")
        if query:
            lines.append(f"Query: {query}")
        if summary:
            lines.append(f"Finding: {summary}")

        sources = row.get("sources") or []
        usable = [
            s for s in sources
            if isinstance(s, Mapping)
            and (s.get("url") or s.get("title") or s.get("snippet"))
        ][:max_sources_per_item]

        if usable:
            lines.append("Sources:")
            for source in usable:
                handle = f"S{counter}"
                counter += 1

                citation = AnswerCitation(
                    handle=handle,
                    artifact_id=source.get("artifact_id"),
                    source_excerpt_id=source.get("source_excerpt_id"),
                    title=source.get("title"),
                    url=source.get("url"),
                    excerpt=source.get("snippet"),
                    metadata={
                        "query": query,
                        "evidence_item": i,
                    },
                )
                citations[handle] = citation

                label = citation.title or citation.url or handle
                lines.append(f"- [[{handle}]] {label}")
                if citation.url:
                    lines.append(f"  URL: {citation.url}")
                if citation.excerpt:
                    lines.append(f"  Excerpt: {citation.excerpt[:700]}")

        lines.append("")

    text = "\n".join(lines).strip()
    if len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n\n[Evidence brief truncated.]"

    return text, citations


def cited_handles(text: str) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []

    text = _strip_markdown_code(text)
    
    for match in _CITE.finditer(text):
        handle = match.group(1)
        if handle not in seen:
            seen.add(handle)
            ordered.append(handle)

    return ordered


def append_references(
    text: str,
    citations: Mapping[str, AnswerCitation],
    *,
    require_known: bool = True,
) -> tuple[str, list[AnswerCitation]]:
    handles = cited_handles(text)
    unknown = [h for h in handles if h not in citations]

    if unknown and require_known:
        raise ValueError(f"Response cited unknown source handles: {unknown!r}")

    used = [citations[h] for h in handles if h in citations]
    if not used:
        return text, []

    lines = ["", "## References"]
    for citation in used:
        label = citation.title or citation.url or citation.handle
        lines.append(f"[{citation.handle}] {label}")
        if citation.url and label != citation.url:
            lines.append(f"    {citation.url}")
        if citation.excerpt:
            excerpt = citation.excerpt.strip().replace("\n", " ")
            lines.append(f"    Excerpt: “{excerpt[:500]}”")

    return text.rstrip() + "\n".join(lines), used
