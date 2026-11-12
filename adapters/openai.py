"""
Normalized OpenAI model adapter.

The adapter owns provider-specific request translation, streaming, accounting,
pricing, and availability checks. It does not select models or apply planner
policy.

Legacy module-level functions remain as compatibility wrappers at the bottom.
"""

from __future__ import annotations

import os
import threading
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator, Mapping, Sequence

from dotenv import load_dotenv
from openai import OpenAI

from .. import budget
from ..modelselect.types import ModelMetadataOverrides


TRAINING_END: dict[str, str] = {
    "gpt-5.4-nano": "2025-08",
    "gpt-4o": "2023-10",
    "gpt-4o-mini": "2023-10",
    "gpt-4-turbo-preview": "2023-04",
    "gpt-4": "2021-09",
    "gpt-3.5-turbo-0125": "2021-09",
    "gpt-3.5-turbo": "2021-09",
}

_lock = threading.Lock()
_initialized = False

def initialize_openai_resources(client) -> None:
    global _initialized
    with _lock:
        if _initialized:
            return

        # Property access performs SDK-local imports; no API requests occur.
        _ = client.chat
        _ = client.responses

        _initialized = True

@dataclass
class OpenAIAdapter:
    """Concrete adapter for OpenAI Chat Completions."""

    client: Any
    provider_model_name: str
    temperature: float = 1.0
    default_max_tokens: int = 4096
    verbosity: str | None = None

    # Preserve the old per-million-token pricing default.
    input_cost_per_million: float = 100.00
    output_cost_per_million: float = 200.00

    token_in_count: int = field(default=0, init=False)
    token_out_count: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    @classmethod
    def from_env(cls, provider_model_name: str, **kwargs: Any) -> "OpenAIAdapter":
        """Construct an adapter using OPENAI_API_KEY."""
        load_dotenv()
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        initialize_openai_resources(client)
        return cls(
            client=client,
            provider_model_name=provider_model_name,
            **kwargs,
        )

    def fillin_training_end(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return a copy with TRAINING_END replaced in the first message."""
        result = deepcopy(list(messages))
        if not result:
            return result

        content = result[0].get("content")
        if isinstance(content, str):
            result[0]["content"] = content.replace(
                "TRAINING_END",
                TRAINING_END.get(self.provider_model_name, "2021-09"),
            )
        return result

    def _record_input(self, messages: Sequence[Mapping[str, Any]]) -> None:
        with self._lock:
            self.token_in_count += budget.chat_tokens(messages)

    def _record_output(self, tokens: int | None) -> None:
        if tokens is not None:
            with self._lock:
                self.token_out_count += tokens

    def _request_kwargs(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        print("ACTUALLY CALLING: " + self.provider_model_name.split('@', 1)[0].strip("'"))
        kwargs: dict[str, Any] = {
            "model": self.provider_model_name.split('@', 1)[0].strip("'"),
            "messages": self.fillin_training_end(messages),
            "stream": stream,
            "temperature": self.temperature,
            "max_completion_tokens": (
                self.default_max_tokens if max_tokens is None else max_tokens
            ),
        }
        if self.verbosity is not None:
            kwargs["verbosity"] = self.verbosity
        return kwargs

    def chat_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str:
        """Return one complete assistant response and account for its tokens."""
        self._record_input(messages)
        completion = self.client.chat.completions.create(
            **self._request_kwargs(messages, max_tokens, stream=False)
        )

        self._record_output(getattr(completion.usage, "completion_tokens", None))
        return completion.choices[0].message.content or ""

    def stream_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield response fragments and account for input/output tokens."""
        self._record_input(messages)

        print(messages)
        
        stream = self.client.chat.completions.create(
            **self._request_kwargs(messages, max_tokens, stream=True),
            stream_options={"include_usage": True},
        )

        # OpenAI sends final usage in a chunk with no choices.
        fallback_chunk_count = 0
        reported_output_tokens: int | None = None

        for chunk in stream:
            usage = getattr(chunk, "usage", None)
            if usage is not None:
                reported_output_tokens = getattr(usage, "completion_tokens", None)

            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue

            content = getattr(choices[0].delta, "content", None)
            print(content, end="")
            if content:
                fallback_chunk_count += 1
                yield content

        # Preserve the former approximate behavior when final usage is absent.
        self._record_output(
            reported_output_tokens
            if reported_output_tokens is not None
            else fallback_chunk_count
        )

    def chat_response_nobudget(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str:
        """Compatibility method: make a request without updating counters."""
        completion = self.client.chat.completions.create(
            **self._request_kwargs(messages, max_tokens, stream=False)
        )
        return completion.choices[0].message.content or ""

    def allowed(self, tokens: int) -> bool:
        """Hook for external budget enforcement; presently unrestricted."""
        return True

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

    def modelselect_request_metadata(self) -> dict[str, Any]:
        """Stable request settings that can affect observed performance."""
        return {
            "provider_model_name": self.provider_model_name,
            "temperature": self.temperature,
            "verbosity": self.verbosity,
            "default_max_tokens": self.default_max_tokens,
        }

    def modelselect_overrides(self, *, model_id, catalog_row):
        name = model_id.lower()

        if "image" in name:
            return ModelMetadataOverrides(
                add_capabilities=("image_generation", "specialized_image_model"),
                remove_capabilities=("general_chat", "javascript_planning"),
                metadata={
                    "modelselect_specialization": "image_generation",
                    "general_text_suitability": "poor",
                },
                quality_multiplier=0.25,
            )

        if "codex" in name:
            return ModelMetadataOverrides(
                add_capabilities=("code_generation", "code_specialist"),
                remove_capabilities=("general_chat",),
                metadata={
                    "modelselect_specialization": "code",
                    "general_text_suitability": "limited",
                },
                quality_multiplier=0.65,
            )

        scaling = {"o1": 0.,
                   "o3": 0.,
                   "o4-mini": 0.,
                   "o4": 0.7,
                   "gpt-oss": 0.25,
                   "gpt-4": 0.75,
                   "gpt-5": 0.85,
                   "gpt-6": 0.9}
        for code in scaling:
            if code in name:
                if scaling[code] == 0:
                    return ModelMetadataOverrides(disabled=True)
                return ModelMetadataOverrides(quality_multiplier=scaling[code])

        return ModelMetadataOverrides()

    
# ---------------------------------------------------------------------------
# Temporary compatibility facade for existing `from ... import stream_response`
# callers. New planner code should instantiate/register OpenAIAdapter directly.
# ---------------------------------------------------------------------------

_default_chat_adapter = OpenAIAdapter.from_env("gpt-5.4-nano")
_default_stream_adapter = OpenAIAdapter.from_env(
    "gpt-5.6-terra",
    default_max_tokens=3000,
    verbosity="low",
)


def fillin_training_end(messages: Sequence[Mapping[str, Any]], model: str):
    return OpenAIAdapter(
        client=_default_chat_adapter.client,
        provider_model_name=model,
    ).fillin_training_end(messages)


def single_prompt(prompt: str, system_message: str | None = None) -> str:
    if system_message is None:
        system_message = (
            'You are a helpful, super-intelligent AI assistant, called '
            '"Arachne" (she/her), for James Rising, an interdisciplinary '
            "modeler and father of two boys. You support James in pursuing "
            "global sustainability and a vibrant, enlightened life. "
            "Most recent training data: TRAINING_END; Current time: "
            + datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

    messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    if system_message:
        messages.insert(0, {"role": "system", "content": system_message})
    return _default_chat_adapter.chat_response(messages)


def chat_response(messages, max_tokens=None):
    return _default_chat_adapter.chat_response(messages, max_tokens)


def stream_response(messages, max_tokens=None):
    return _default_stream_adapter.stream_response(messages, max_tokens)


def chat_response_nobudget(messages):
    return _default_chat_adapter.chat_response_nobudget(messages)


def allowed(tokencount):
    return _default_chat_adapter.allowed(tokencount)


def cost(intokens, outtokens):
    return _default_chat_adapter.estimate_cost(intokens, outtokens)
