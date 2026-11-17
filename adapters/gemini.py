"""
Concrete implementation of `adapters.base.ModelAdapter` for one provider.

This file translates normalized message structures, max_tokens, streaming
events, errors, token accounting, and provider health into the base protocol.

Public constructor template:

class GoogleAdapter:
    def __init__(self, client: Any, provider_model_name: str, ...): ...
    def chat_response(self, messages, max_tokens=None) -> str: ...
    def stream_response(self, messages, max_tokens=None) -> Iterator[str]: ...
    def allowed(self, tokens: int) -> bool: ...
    def estimate_cost(self, prompt_tokens, completion_tokens) -> float | None: ...

Caller: registry.py registers the adapter through:
    Planner.register_model(adapter, model_id=..., cost_per_million_tokens=...)

This module must not contain task policy, tool selection, persistence policy,
or durable user-memory logic.
"""
from __future__ import annotations

import os
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping, Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types

from .. import budget
from ..modelselect.types import ModelMetadataOverrides

class EmptyModelResponseError(RuntimeError):
    pass

def _stream_diagnostics(chunk: Any) -> dict[str, Any]:
    candidates = getattr(chunk, "candidates", None) or []
    candidate = candidates[0] if candidates else None
    return {
        "candidate_count": len(candidates),
        "finish_reason": str(getattr(candidate, "finish_reason", None)),
        "finish_message": getattr(candidate, "finish_message", None),
        "prompt_feedback": repr(getattr(chunk, "prompt_feedback", None)),
        "usage_metadata": repr(getattr(chunk, "usage_metadata", None)),
    }

def _content_to_text(content: Any) -> str:
    """Best-effort conversion from normalized message content to Gemini text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content

    # OpenAI-style multimodal-ish content:
    # [{"type": "text", "text": "..."}, ...]
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        pieces: list[str] = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text")
                if isinstance(text, str):
                    pieces.append(text)
        return "\n".join(pieces)

    return str(content)

@dataclass
class GoogleAdapter:
    """Concrete adapter for Google Gemini generate_content."""

    client: Any
    provider_model_name: str
    api_mode: str = "generate_content"
    temperature: float | None = None
    default_max_tokens: int = 4096

    # Defaults are conservative placeholders. Override from catalog/registry.
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0

    # Optional local quota guards. Set to None to disable.
    rpm: Any = None
    tpm: Any = None
    rpd: Any = None

    token_in_count: int = field(default=0, init=False)
    token_out_count: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _compatible_with_generate_content: bool = field(default=True, init=False)
    
    @classmethod
    def from_env(cls, provider_model_name: str, **kwargs: Any) -> "GoogleAdapter":
        """Construct an adapter using GEMINI_API_KEY."""
        load_dotenv()
        client = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY"),
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    initial_delay=1.0,
                    attempts=5,
                    http_status_codes=[408, 429, 500, 502, 503, 504],
                ),
                timeout=120 * 1000,
            ),
        )
        return cls(client=client, provider_model_name=provider_model_name, **kwargs)

    def _record_input(self, messages: Sequence[Mapping[str, Any]]) -> None:
        with self._lock:
            self.token_in_count += budget.chat_tokens(messages)

    def _record_output(self, tokens: int | None) -> None:
        if tokens is not None:
            with self._lock:
                self.token_out_count += tokens

    def _translate_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], str | None]:
        """
        Convert normalized chat messages to Gemini contents plus system_instruction.

        Gemini uses roles "user" and "model". System messages are moved into
        GenerateContentConfig.system_instruction.
        """
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []

        for message in messages:
            role = message.get("role", "user")
            text = _content_to_text(message.get("content"))

            if role == "system":
                if text:
                    system_parts.append(text)
                continue

            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                {
                    "role": gemini_role,
                    "parts": [{"text": text}],
                }
            )

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return contents, system_instruction

    def _config(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None,
    ) -> tuple[list[dict[str, Any]], types.GenerateContentConfig]:
        contents, system_instruction = self._translate_messages(messages)

        kwargs: dict[str, Any] = {
            "max_output_tokens": (
                self.default_max_tokens if max_tokens is None else max_tokens
            ),
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction

        return contents, types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _response_text(response: Any) -> str:
        candidates = getattr(response, "candidates", None) or []
        pieces = []

        for candidate in candidates:
            content = getattr(candidate, "content", None)
            for part in (getattr(content, "parts", None) or []):
                text = getattr(part, "text", None)
                if isinstance(text, str):
                    pieces.append(text)

        if pieces:
            return "".join(pieces)

        try:
            text = getattr(response, "text", None)
            return text if isinstance(text, str) else ""
        except Exception:
            return ""

    @staticmethod
    def _output_tokens_from_usage(response_or_chunk: Any) -> int | None:
        usage = getattr(response_or_chunk, "usage_metadata", None)
        if usage is None:
            return None

        # google-genai commonly exposes candidates_token_count.
        tokens = getattr(usage, "candidates_token_count", None)
        if tokens is not None:
            return tokens

        # Fallback names, in case SDK versions differ.
        tokens = getattr(usage, "output_token_count", None)
        if tokens is not None:
            return tokens

        return None

    def chat_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str:
        """Return one complete assistant response and account for its tokens."""
        self._record_input(messages)
        contents, config = self._config(messages, max_tokens)

        try:
            response = self.client.models.generate_content(
                model=self.provider_model_name,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            self._handle_provider_error(exc)
            raise

        self._record_output(self._output_tokens_from_usage(response))
        return self._response_text(response)

    def stream_response(self, messages, max_tokens=None) -> Iterator[str]:
        self._record_input(messages)
        contents, config = self._config(messages, max_tokens)

        text_chunks = 0
        fallback_char_count = 0
        reported_output_tokens = None
        last_diagnostics = {}

        try:
            stream = self.client.models.generate_content_stream(
                model=self.provider_model_name,
                contents=contents,
                config=config,
            )

            for chunk in stream:
                last_diagnostics = _stream_diagnostics(chunk)

                tokens = self._output_tokens_from_usage(chunk)
                if tokens is not None:
                    reported_output_tokens = tokens

                text = self._response_text(chunk)
                if text:
                    text_chunks += 1
                    fallback_char_count += len(text)
                    yield text

        except Exception as exc:
            self._handle_provider_error(exc)
            raise
        finally:
            self._record_output(
                reported_output_tokens
                if reported_output_tokens is not None
                else max(0, fallback_char_count // 4)
            )

        if text_chunks == 0:
            raise EmptyModelResponseError(
                "Gemini stream completed without text. "
                f"model={self.provider_model_name!r}; "
                f"diagnostics={last_diagnostics!r}"
            )

    def chat_response_nobudget(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str:
        """Compatibility method: make a request without updating counters."""
        contents, config = self._config(messages, max_tokens)

        response = self.client.models.generate_content(
            model=self.provider_model_name,
            contents=contents,
            config=config,
        )
        return self._response_text(response)

    def allowed(self, tokens: int) -> bool:
        """Return whether this model is executable by this adapter."""
        return (
            self.api_mode == "generate_content"
            and self._compatible_with_generate_content
            and (self.rpm is None or self.rpm.allowed())
            and (self.tpm is None or self.tpm.allowed(tokens))
            and (self.rpd is None or self.rpd.allowed())
        )

    def estimate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float:
        return (
            self.input_cost_per_million * prompt_tokens / 1_000_000
            + self.output_cost_per_million * completion_tokens / 1_000_000
        )

    # Legacy name retained for callers using adapter.cost(...).
    cost = estimate_cost

    def modelselect_overrides(self, *, model_id, catalog_row):
        name = model_id.lower()

        if "omni" in name and "preview" in name:
            return ModelMetadataOverrides(
                disabled=True,
                remove_capabilities=("general_chat", "javascript_planning"),
                metadata={
                    "modelselect_specialization": "interactions_api_only",
                    "disabled_reason": (
                        "This application currently implements Gemini "
                        "generate_content, not the Interactions API."
                    ),
                },
                quality_multiplier=0.0,
            )
        
        if "embedding" in name:
            return ModelMetadataOverrides(
                add_capabilities=("embedding",),
                remove_capabilities=("general_chat", "javascript_planning"),
                metadata={
                    "modelselect_specialization": "embedding",
                    "general_text_suitability": "poor",
                },
                quality_multiplier=0.0,
            )

        if "image" in name or "imagen" in name:
            return ModelMetadataOverrides(
                add_capabilities=("image_generation", "specialized_image_model"),
                remove_capabilities=("general_chat", "javascript_planning"),
                metadata={
                    "modelselect_specialization": "image_generation",
                    "general_text_suitability": "poor",
                },
                quality_multiplier=0.25,
            )

        scaling = {
            "gemini-1.5-flash": 0.55,
            "gemini-1.5-pro": 0.70,
            "gemini-2.0-flash": 0.72,
            "gemini-2.5-flash-lite": 0.65,
            "gemini-2.5-flash": 0.78,
            "gemini-2.5-pro": 0.88,
            "gemini-3": 0.92,
        }

        for code, multiplier in scaling.items():
            if code in name:
                if multiplier == 0:
                    return ModelMetadataOverrides(disabled=True)
                return ModelMetadataOverrides(quality_multiplier=multiplier)

        return ModelMetadataOverrides()

    @staticmethod
    def _is_unsupported_generate_content_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return (
            "only supports interactions api" in text
            or "requires interactions api" in text
            or "does not support generate_content" in text
        )

    def _handle_provider_error(self, exc: Exception) -> None:
        if self._is_unsupported_generate_content_error(exc):
            self._compatible_with_generate_content = False
            
