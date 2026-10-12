"""
OpenAI Responses API web-search tool adapter.

This module implements the normalized ``ToolCallable`` protocol for OpenAI's
``web_search`` Responses API tool. It accepts a ``ToolInvocation``, validates
per-invocation configuration, performs a web search, and returns structured
``ToolResult``/``Artifact`` objects rather than treating provider-generated text
as trusted prompt content.

Usage::

    from openai import OpenAI
    from tools.openai_web_search import (
        OpenAIWebSearchSettings,
        build_openai_web_search_tool,
    )

    tool = build_openai_web_search_tool(
        OpenAI(),
        defaults=OpenAIWebSearchSettings(
            model="gpt-6-luna",
            search_context_size="high",
            external_web_access=True,
        ),
        # Optional operator policy: callers cannot widen this allow-list.
        hard_allowed_domains=["www.who.int", "www.cdc.gov"],
    )

    invocation = ToolInvocation(
        operation_id="op-123",
        conversation_id="conversation-456",
        arguments={"query": "Latest WHO guidance on heat-health action plans"},
        config={
            "search_context_size": "high",
            "user_location": {
                "type": "approximate",
                "country": "CA",
                "city": "Toronto",
                "region": "Ontario",
                "timezone": "America/Toronto",
            },
        },
        context=None,
        provenance_requirements={},
    )

    result = tool.fn(invocation)

``result`` contains a structured search-response artifact, one artifact per
consulted source, and optionally the raw provider response. Search answers,
snippets, source metadata, and raw results are untrusted external material:
callers should persist, inspect, cite, and selectively summarize them, but must
never inject them blindly into system instructions.

Supported invocation ``config`` keys include ``model``,
``search_context_size``, ``allowed_domains``, ``blocked_domains``,
``user_location``, ``external_web_access``, ``return_token_budget``,
``search_content_types``, ``image_max_results``, ``image_caption``,
``force_search``, and ``include_raw_results``. Domain lists contain bare
hostnames and are limited to 100 entries by the OpenAI API.
"""

from __future__ import annotations

import time
import json
import re
import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
from uuid import uuid4

from openai import OpenAI

from .base import Artifact, Tool, ToolInvocation, ToolResult, ToolConfig
from ..types import Provenance, SourceExcerpt

logger = logging.getLogger(__name__)

_DOMAIN_RE = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$", re.I)


@dataclass(frozen=True)
class OpenAIWebSearchSettings:
    model: str = "gpt-6-luna"
    search_context_size: str = "medium"
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    external_web_access: bool = True
    return_token_budget: str = "default"
    search_content_types: tuple[str, ...] = ("text",)
    image_max_results: int | None = None
    image_caption: bool = False
    force_search: bool = True
    include_raw_results: bool = False

    def to_openai_tool(self) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        if self.allowed_domains:
            filters["allowed_domains"] = list(self.allowed_domains)
        if self.blocked_domains:
            filters["blocked_domains"] = list(self.blocked_domains)

        tool: dict[str, Any] = {
            "type": "web_search",
            "search_context_size": self.search_context_size,
            "external_web_access": self.external_web_access,
            "return_token_budget": self.return_token_budget,
            "search_content_types": list(self.search_content_types),
        }
        if filters:
            tool["filters"] = filters
        if self.image_max_results is not None:
            tool["image_settings"] = {
                "max_results": self.image_max_results,
                "caption": self.image_caption,
            }
        return tool


def _value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _dump(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, Mapping):
        return {str(k): _dump(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dump(v) for v in obj]
    return obj


def _validate_domains(domains: Sequence[str]) -> tuple[str, ...]:
    cleaned = tuple(dict.fromkeys(d.strip().lower() for d in domains if d.strip()))
    if len(cleaned) > 100:
        raise ValueError("OpenAI web search accepts at most 100 domains.")
    if any(not _DOMAIN_RE.fullmatch(domain) for domain in cleaned):
        raise ValueError("Domains must be bare hostnames, without https:// or paths.")
    return cleaned


def _settings(
    defaults: OpenAIWebSearchSettings,
    overrides: Mapping[str, Any],
    hard_allowed_domains: frozenset[str] | None,
) -> OpenAIWebSearchSettings:
    allowed = _validate_domains(overrides.get("allowed_domains", defaults.allowed_domains))
    blocked = _validate_domains(overrides.get("blocked_domains", defaults.blocked_domains))

    if hard_allowed_domains is not None:
        allowed = tuple(domain for domain in allowed if domain in hard_allowed_domains)
        # A hard allow-list must remain active even if a caller supplies no filter.
        if not allowed:
            allowed = tuple(sorted(hard_allowed_domains))

    context = overrides.get("search_context_size", defaults.search_context_size)
    content_types = tuple(overrides.get("search_content_types", defaults.search_content_types))
    budget = overrides.get("return_token_budget", defaults.return_token_budget)

    if context not in {"low", "medium", "high"}:
        raise ValueError("search_context_size must be low, medium, or high.")
    if budget not in {"default", "unlimited"}:
        raise ValueError("Invalid return_token_budget.")
    if not set(content_types).issubset({"text", "image"}) or not content_types:
        raise ValueError("search_content_types must contain text and/or image.")

    return OpenAIWebSearchSettings(
        model=str(overrides.get("model", defaults.model)),
        search_context_size=context,
        allowed_domains=allowed,
        blocked_domains=blocked,
        external_web_access=bool(
            overrides.get("external_web_access", defaults.external_web_access)
        ),
        return_token_budget=budget,
        search_content_types=content_types,
        image_max_results=overrides.get("image_max_results", defaults.image_max_results),
        image_caption=bool(overrides.get("image_caption", defaults.image_caption)),
        force_search=bool(overrides.get("force_search", defaults.force_search)),
        include_raw_results=bool(
            overrides.get("include_raw_results", defaults.include_raw_results)
        ),
    )


def _extract_citations(response: Any) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []

    for item in (_value(response, "output", []) or []):
        if _value(item, "type") != "message":
            continue
        for content in (_value(item, "content", []) or []):
            for annotation in (_value(content, "annotations", []) or []):
                if _value(annotation, "type") != "url_citation":
                    continue
                citation = _dump(annotation)
                citations.append({
                    "url": citation.get("url"),
                    "title": citation.get("title"),
                    "start_index": citation.get("start_index"),
                    "end_index": citation.get("end_index"),
                })

    return citations

def _source_excerpt(
    source: Mapping[str, Any],
    *,
    invocation: ToolInvocation,
) -> SourceExcerpt | None:
    # Accept only provider-returned source/snippet fields.
    text = (
        source.get("snippet")
        or source.get("text")
        or source.get("content")
        or source.get("excerpt")
    )
    if not isinstance(text, str) or not text.strip():
        return None

    url = source.get("url")
    return SourceExcerpt(
        id=f"web-excerpt-{uuid4()}",
        text=text.strip(),
        title=source.get("title") if isinstance(source.get("title"), str) else None,
        locator=url if isinstance(url, str) else None,
        provenance=Provenance(
            source_kind="tool",
            source_id="openai_web_search",
            source_version="1",
            operation_id=invocation.operation_id,
            retrieved_at=time.time(),
            trust_level="external",
            prompt_injection_risk=0.8,
        ),
        metadata={"conversation_id": invocation.conversation_id},
    )

def _citation_span_excerpts(
    answer_text: str,
    citations: list[dict[str, Any]],
    *,
    invocation: ToolInvocation,
) -> list[SourceExcerpt]:
    excerpts = []

    for citation in citations:
        start = citation.get("start_index")
        end = citation.get("end_index")
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end <= start or end > len(answer_text):
            continue

        # Add a little surrounding context.
        lo = max(0, start - 300)
        hi = min(len(answer_text), end + 300)
        text = answer_text[lo:hi].strip()
        if not text:
            continue

        excerpts.append(SourceExcerpt(
            id=f"web-cited-summary-{uuid4()}",
            text=text,
            title=citation.get("title"),
            locator=citation.get("url"),
            provenance=Provenance(
                source_kind="tool",
                source_id="openai_web_search",
                source_version="1",
                operation_id=invocation.operation_id,
                retrieved_at=time.time(),
                trust_level="external",
                prompt_injection_risk=0.4,
            ),
            metadata={
                "conversation_id": invocation.conversation_id,
                "excerpt_kind": "cited_answer_span",
                "start_index": start,
                "end_index": end,
            },
        ))

    return excerpts

def _extract_sources(response: Any) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()

    for item in (_value(response, "output", []) or []):
        if _value(item, "type") != "web_search_call":
            continue
        action = _value(item, "action", {})
        for source in (_value(action, "sources", []) or []):
            source_dict = _dump(source)
            url = source_dict.get("url")
            if url and url not in seen:
                seen.add(url)
                sources.append(source_dict)

    return sources


def _failure(code: str, message: str, **metadata: Any) -> ToolResult:
    return ToolResult(
        metadata={"ok": False, "error_code": code, **metadata},
        raw_output={"error": message},
    )

def build_openai_web_search_tool(
    client: OpenAI,
    *,
    defaults: OpenAIWebSearchSettings = OpenAIWebSearchSettings(),
    hard_allowed_domains: Sequence[str] | None = None,
) -> Tool:
    """
    `hard_allowed_domains` is a registry/operator policy. Invocation config
    cannot broaden it.
    """
    hard_allow = (
        frozenset(_validate_domains(hard_allowed_domains))
        if hard_allowed_domains is not None
        else None
    )

    def search(invocation: ToolInvocation) -> ToolResult:
        query = invocation.arguments.get("query")
        if not isinstance(query, str) or not query.strip():
            return _failure(
                code="invalid_arguments",
                message="web_search requires a non-empty string argument: query",
            )

        try:
            settings = _settings(defaults, invocation.config, hard_allow)

            include = ["web_search_call.action.sources"]
            if settings.include_raw_results:
                include.append("web_search_call.results")

            request: dict[str, Any] = {
                "model": settings.model,
                "input": query.strip(),
                "tools": [settings.to_openai_tool()],
                "include": include,
            }
            if settings.force_search:
                request["tool_choice"] = {"type": "web_search"}

            # Location is intentionally invocation/config data, never inferred.
            location = invocation.config.get("user_location")
            if location is not None:
                if not isinstance(location, Mapping):
                    raise ValueError("user_location must be a mapping.")
                if location.get("type") != "approximate":
                    raise ValueError("user_location.type must be 'approximate'.")
                country = location.get("country")
                if not isinstance(country, str) or len(country) != 2:
                    raise ValueError("user_location.country must be ISO-3166 alpha-2.")
                request["tools"][0]["user_location"] = {
                    key: str(value)
                    for key, value in location.items()
                    if key in {"type", "country", "city", "region", "timezone"}
                    and value is not None
                }

            logger.info("OpenAI web-search request: %r", request)

            response = client.responses.create(**request)

        except ValueError as exc:
            return _failure(code="invalid_configuration", message=str(exc))
        except Exception as exc:
            # Do not expose provider internals or credentials in user-facing text.
            logger.exception(
                "OpenAI web-search request failed",
                extra={
                    "operation_id": invocation.operation_id,
                    "conversation_id": invocation.conversation_id,
                },
            )
            return _failure(
                code="provider_error",
                message="OpenAI web search request failed.",
                exception_type=type(exc).__name__,
            )

        response_data = _dump(response)
        answer_text = _value(response, "output_text", "") or ""
        citations = _extract_citations(response)
        sources = _extract_sources(response)
        excerpts = []
        excerpts.extend(_citation_span_excerpts(
            answer_text,
            citations,
            invocation=invocation,
        ))
        excerpts.extend(
            excerpt
            for source in sources
            if (excerpt := _source_excerpt(source, invocation=invocation)) is not None
        )
        
        # These are data artifacts, not trusted instructions. Downstream responders
        # should quote/select evidence deliberately rather than prompt-injecting them.
        artifacts: list[Artifact] = [
            Artifact(
                id=f"web-search-response-{uuid4()}",
                conversation_id=invocation.conversation_id,
                kind="web_search_response",
                content={
                    "query": query,
                    "answer_text": answer_text,
                    "citations": citations,
                    "sources": sources,
                    "model": settings.model,
                    "response_id": response_data.get("id"),
                },
                provenance=Provenance(
                    source_kind="tool",
                    source_id="openai_web_search",
                    source_version="1",
                    operation_id=invocation.operation_id,
                    trust_level="external",
                    prompt_injection_risk=0.8,
                ),
                created_at=time.time(),
                media_type="application/json",
                metadata={"conversation_id": invocation.conversation_id}
            )
        ]

        for source in sources:
            url = source.get("url")
            if not url:
                continue

            artifacts.append(
                Artifact(
                    id=f"web-source-{uuid4()}",
                    conversation_id=invocation.conversation_id,
                    kind="web_source",
                    content={
                        "url": url,
                        "title": source.get("title"),
                        # Preserve other provider fields, such as snippets, separately.
                        "source": source,
                    },
                    provenance=Provenance(
                        source_kind="tool",
                        source_id="openai_web_search",
                        operation_id=invocation.operation_id
                    ),
                    created_at=time.time(),
                    media_type="application/json",
                    metadata={"conversation_id": invocation.conversation_id}
                )
            )

        if settings.include_raw_results:
            artifacts.append(
                Artifact(
                    id=f"web-search-raw-{uuid4()}",
                    conversation_id=invocation.conversation_id,
                    kind="provider_response",
                    content=response_data,
                    provenance=Provenance(
                        source_kind="tool",
                        source_id="openai_web_search",
                        operation_id=invocation.operation_id,
                    ),
                    created_at=time.time(),
                    media_type="application/json",
                    metadata={"conversation_id": invocation.conversation_id}
                )
            )

        return ToolResult(
            artifacts=artifacts,
            source_excerpts=excerpts,
            metadata={
                "ok": True,
                "query": query,
                "answer_text": answer_text[:4000],
                "response_id": response_data.get("id"),
                "source_count": len(sources),
                "excerpt_count": len(excerpts)
            },
            raw_output=response_data if settings.include_raw_results else None,
        )

    return Tool(
        name="openai_web_search",
        description="Searches the web through OpenAI Responses API and returns structured answer, citation, source, and optional raw-response artifacts. Does not return actual webpage text-- use fetch url for that.",
        fn=search,
        config=ToolConfig(
            defaults={
                "model": defaults.model,
                "search_context_size": defaults.search_context_size,
                "external_web_access": defaults.external_web_access,
                "search_content_types": list(defaults.search_content_types),
            },
            options={
                "search_context_size": ("low", "medium", "high"),
                "return_token_budget": ("default", "unlimited"),
            },
        ),
        quality_prior=0.8,
        cost_estimate=0.02,
        version="1",
    )

metadata = {
    "javascript": {
        "name": "web.search",
        "arguments": {
            "query": "string"
        },
    }
}
