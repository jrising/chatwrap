"""
Bounded registered LLM-generation tool.

This tool generates text as untrusted data. It does not execute returned
JavaScript plans; RegistryToolExecutor / RecursivePlanCoordinator own that
policy and may inspect metadata["value"]["text"] after this tool returns.

Model choice is injected through ``resolve_model_id``. This keeps the tool
compatible with the Planner's registered-model selection policy rather than
embedding a provider-specific model-routing policy here.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Mapping, Protocol

from ..types import Artifact, Provenance, ToolInvocation, ToolResult

MAX_PROMPT_CHARS = 32_000
DEFAULT_MAX_TOKENS = 600
MAX_MAX_TOKENS = 4_096


class ModelResolver(Protocol):
    """
    Resolve an explicitly requested model, or select an ordinary eligible
    registered model when requested_model_id is None.

    Implementations should reject unknown/disallowed models.
    """

    def __call__(
        self,
        invocation: ToolInvocation,
        requested_model_id: str | None,
    ) -> str: ...


def build_llm_text_tool(
    client: Any,
    *,
    resolve_model_id: ModelResolver,
    default_max_tokens: int = DEFAULT_MAX_TOKENS,
    max_tokens_limit: int = MAX_MAX_TOKENS,
) -> Callable[[ToolInvocation], ToolResult]:
    """
    Build a typed OpenAI-Responses-backed text-generation tool.

    Expected invocation arguments:
        {
          "prompt": str,
          "model_id": str | None,       # optional; resolver remains authority
          "max_tokens": int | None,     # bounded
          "instructions": str | None,   # optional bounded system instruction
        }

    The returned text is available at:
        result.metadata["value"]["text"]

    It is also retained as an Artifact for provenance and later inspection.
    """

    if not 1 <= default_max_tokens <= max_tokens_limit:
        raise ValueError("default_max_tokens must be within the configured limit.")

    def llm_text(invocation: ToolInvocation) -> ToolResult:
        arguments = invocation.arguments
        prompt = _required_string(arguments, "prompt", max_chars=MAX_PROMPT_CHARS)

        requested_model_id = _optional_string(arguments, "model_id", max_chars=200)
        instructions = _optional_string(
            arguments,
            "instructions",
            max_chars=8_000,
        )
        max_tokens = _bounded_int(
            arguments.get(
                "max_tokens",
                invocation.config.get("max_tokens", default_max_tokens),
            ),
            name="max_tokens",
            minimum=1,
            maximum=max_tokens_limit,
        )

        model_id = resolve_model_id(invocation, requested_model_id)
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("resolve_model_id must return a non-empty model ID.")

        started_at = time.time()
        response = client.responses.create(
            model=model_id,
            instructions=instructions,
            input=prompt,
            max_output_tokens=max_tokens,
        )
        completed_at = time.time()

        text = _response_text(response)
        usage = _response_usage(response)

        artifact = Artifact(
            id=str(uuid.uuid4()),
            conversation_id=invocation.conversation_id,
            kind="llm_text",
            content={
                "text": text,
                "model_id": model_id,
                "generation": {
                    "max_tokens": max_tokens,
                    "started_at": started_at,
                    "completed_at": completed_at,
                    "latency_s": completed_at - started_at,
                    "usage": usage,
                },
            },
            provenance=Provenance(
                source_kind="model",
                source_id=model_id,
                operation_id=invocation.operation_id,
                retrieved_at=completed_at,
                trust_level="untrusted",
                prompt_injection_risk=0.5,
            ),
            created_at=completed_at,
            media_type="text/plain",
            metadata={
                "tool_name": "llm_text",
                "operation_id": invocation.operation_id,
            },
        )

        # ``value`` is deliberately JSON-safe and is the executor-facing
        # result. Recursive plan handling may parse value["text"], but this
        # tool itself never interprets generated text as executable.
        return ToolResult(
            artifacts=[artifact],
            metadata={
                "ok": True,
                "value": {
                    "text": text,
                    "model_id": model_id,
                    "usage": usage,
                    "artifact_id": artifact.id,
                },
            },
        )

    return llm_text


def _required_string(
    arguments: Mapping[str, Any],
    name: str,
    *,
    max_chars: int,
) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name!r} must be a non-empty string.")
    if len(value) > max_chars:
        raise ValueError(f"{name!r} exceeds {max_chars} characters.")
    return value


def _optional_string(
    arguments: Mapping[str, Any],
    name: str,
    *,
    max_chars: int,
) -> str | None:
    value = arguments.get(name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name!r} must be a string when supplied.")
    if len(value) > max_chars:
        raise ValueError(f"{name!r} exceeds {max_chars} characters.")
    return value


def _bounded_int(
    value: Any,
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name!r} must be an integer.")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name!r} must lie in [{minimum}, {maximum}].")
    return value


def _response_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if isinstance(text, str):
        return text

    if isinstance(response, Mapping):
        text = response.get("output_text")
        if isinstance(text, str):
            return text

    raise RuntimeError("Provider response did not contain output_text.")


def _response_usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, Mapping):
        usage = response.get("usage")

    def get(name: str) -> int | None:
        value = usage.get(name) if isinstance(usage, Mapping) else getattr(
            usage, name, None
        )
        return value if isinstance(value, int) and value >= 0 else None

    result = {
        "input_tokens": get("input_tokens"),
        "output_tokens": get("output_tokens"),
        "total_tokens": get("total_tokens"),
    }
    return {key: value for key, value in result.items() if value is not None}
