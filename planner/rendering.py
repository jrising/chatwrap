from typing import Any
from .types import Artifact

def render_artifact_for_llm(artifact: Artifact, *, max_chars: int = 2000) -> str:
    title = None
    url = artifact.uri
    text = ""

    if isinstance(artifact.content, dict):
        source = artifact.content.get("source")
        if isinstance(source, dict):
            title = artifact.content.get("title") or source.get("title")
            url = artifact.uri or artifact.content.get("url") or source.get("url")
            text = source.get("snippet") or source.get("text") or source.get("content") or ""
        else:
            title = artifact.content.get("title") or artifact.content.get("name")
            url = artifact.uri or artifact.content.get("url") or artifact.content.get("locator")
            text = (
                artifact.content.get("snippet")
                or artifact.content.get("summary")
                or artifact.content.get("text")
                or artifact.content.get("answer")
                or artifact.content.get("answer_text")
                or ""
            )
    elif isinstance(artifact.content, str):
        text = artifact.content

    parts = [
        f"Artifact: {artifact.id}",
        f"Kind: {artifact.kind}",
    ]
    if title:
        parts.append(f"Title: {title}")
    if url:
        parts.append(f"URL: {url}")
    if text:
        parts.append("Excerpt:\n" + text[:max_chars])

    return "\n".join(parts)
