from __future__ import annotations

import time
import uuid
from typing import Any, Mapping

from ..javascript.api import javascript_prompt
from ..javascript.runtime import (
    JavaScriptExecutionContext,
    JavaScriptRuntime,
    extract_plan,
)
from chatwrap.modelselect.selector import ModelSelector
from ..persistence import PlannerRepository
from ..registry import Registry
from ..types import (
    Artifact, ExecutionRun, JavaScriptPlan, Provenance,
    ToolConfig, ToolInvocation, ToolResult,
)
from .base import Tool


_ROUTER_KEYS = {
    "model_id", "model_version", "min_quality", "max_latency_s",
    "max_cost_usd", "required_capabilities", "allow_fallback", "purpose",
    "thompson_sampling", "selection_profile",
    "quality_weight", "cost_weight", "latency_weight",
    "benchmark_prior_weight", "evidence_key", "benchmark_profile",
}

_DIRECT_KEYS = _ROUTER_KEYS | {"max_tokens", "system_instructions"}

_SMART_KEYS = {
    *_ROUTER_KEYS,
    "max_tokens",
    "system_instructions",
    "max_recursion_depth",
    "max_operations",
    "max_parallelism",
    "max_wall_time_s",
    "max_loop_iterations",
    "max_output_bytes",
}

def _settings(invocation: ToolInvocation, allowed: set[str]) -> dict[str, Any]:
    settings = dict(invocation.config)
    settings.update({
        key: value for key, value in invocation.arguments.items()
        if key in allowed
    })
    return settings

def _messages(
    invocation: ToolInvocation,
    settings: Mapping[str, Any],
) -> list[dict[str, str]]:
    prompt = invocation.arguments.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a non-empty `prompt` argument.")

    messages = []
    instructions = settings.get("system_instructions")
    if instructions:
        if not isinstance(instructions, str):
            raise ValueError("system_instructions must be a string.")
        messages.append({"role": "system", "content": instructions})
    messages.append({"role": "user", "content": prompt})
    return messages


def _provenance(invocation: ToolInvocation, model_id: str, version: str) -> Provenance:
    return Provenance(
        source_kind="model",
        source_id=model_id,
        source_version=version,
        operation_id=invocation.operation_id,
        retrieved_at=time.time(),
        trust_level="untrusted",
    )

def make_llm_direct_tool() -> Tool:
    """
    One model call selected by ModelSelector.

    Configuration may include all ModelSelector.resolve fields except `messages`.
    Invocation requires `prompt`; it may override routing configuration.
    """

    def invoke(invocation: ToolInvocation) -> ToolResult:
        if invocation.services is None:
            raise RuntimeError("llm.text requires ToolServices.")

        router = invocation.services.model_selector
        
        settings = _settings(invocation, _DIRECT_KEYS)
        messages = _messages(invocation, settings)
        max_tokens = settings.pop("max_tokens", None)

        resolved = router.resolve(
            messages=messages,
            max_tokens=max_tokens,
            **{key: settings[key] for key in _ROUTER_KEYS if key in settings},
        )

        text = resolved.adapter.chat_response(messages, max_tokens=max_tokens)
        provenance = _provenance(
            invocation,
            model_id=resolved.model_id,
            version=resolved.version,
        )

        artifact = Artifact(
            id=str(uuid.uuid4()),
            conversation_id=invocation.conversation_id,
            kind="llm_response",
            media_type="text/plain",
            content=text,
            provenance=provenance,
            created_at=time.time(),
            metadata={
                "resolved_model": {
                    "model_id": resolved.model_id,
                    "model_version": resolved.version,
                    "decision": dict(resolved.decision),
                }
            },
        )
        return ToolResult(
            artifacts=[artifact],
            metadata={
                "ok": True,
                "value": {"text": text},
                "model_id": resolved.model_id,
                "model_version": resolved.version,
                "model_resolution": dict(resolved.decision),
            },
        )

    return Tool(
        name="llm_direct",
        description="Ask one routed LLM for a direct text response.",
        fn=invoke,
        config=ToolConfig(
            defaults={
                "purpose": "tool.llm_direct",
                "allow_fallback": True,
            }
        ),
        version="1",
    )


def make_llm_smart_tool() -> Tool:
    """
    Invoke a routed LLM, extract an optional terminal JS plan, and execute it
    as a bounded child execution run.

    This must be called with provenance_requirements.execution_run_id and
    .response_id when invoked from JavaScriptRuntime.
    """

    def invoke(invocation: ToolInvocation) -> ToolResult:
        if invocation.services is None:
            raise RuntimeError("llm.smart requires ToolServices.")

        router = invocation.services.model_selector
        registry = invocation.services.registry
        repository = invocation.services.repository
        runtime = invocation.services.javascript_runtime
        
        settings = _settings(invocation, _SMART_KEYS)
        max_tokens = settings.pop("max_tokens", None)

        parent_run_id = invocation.provenance_requirements.get("execution_run_id")
        response_id = invocation.provenance_requirements.get("response_id")

        if not isinstance(parent_run_id, str) or not isinstance(response_id, str):
            raise ValueError(
                "llm_smart requires execution_run_id and response_id provenance."
            )

        parent = repository.get_execution_run(parent_run_id)
        if parent is None:
            raise KeyError(f"Unknown parent execution run: {parent_run_id!r}")

        max_depth = int(settings.get("max_recursion_depth", 2))
        child_depth = parent.depth + 1
        if child_depth > max_depth:
            raise RuntimeError(
                f"llm_smart recursion limit exceeded ({child_depth}>{max_depth})."
            )

        messages = _messages(invocation, settings)
        messages.insert(0, {
            "role": "system",
            "content": javascript_prompt(registry),
        })

        resolved = router.resolve(
            messages=messages,
            max_tokens=max_tokens,
            **{key: settings[key] for key in _ROUTER_KEYS if key in settings},
        )
        raw_text = resolved.adapter.chat_response(messages, max_tokens=max_tokens)
        visible_text, generated_plan = extract_plan(raw_text)

        provenance = _provenance(
            invocation, resolved.model_id, resolved.version
        )
        artifacts = [
            Artifact(
                id=str(uuid.uuid4()),
                conversation_id=invocation.conversation_id,
                kind="llm_response",
                content=visible_text,
                media_type="text/plain",
                provenance=provenance,
                created_at=time.time(),
                metadata={
                    "model_id": resolved.model_id,
                    "model_version": resolved.version,
                    "model_resolution": dict(resolved.decision),
                },
            )
        ]

        if generated_plan is None:
            return ToolResult(
                artifacts=artifacts,
                metadata={"ok": True, "text": visible_text, "has_plan": False},
                raw_output=raw_text,
            )

        # Never accept model-selected resource limits. The host sets them.
        child_plan = JavaScriptPlan(
            source=generated_plan.source,
            api_version=generated_plan.api_version,
            max_operations=min(int(settings.get("max_operations", 24)), 24),
            max_parallelism=min(int(settings.get("max_parallelism", 4)), 4),
            max_wall_time_s=min(int(settings.get("max_wall_time_s", 45)), 45),
            max_loop_iterations=min(
                int(settings.get("max_loop_iterations", 15)), 15
            ),
            max_output_bytes=min(
                int(settings.get("max_output_bytes", 250_000)), 250_000
            ),
        )

        child = ExecutionRun(
            id=str(uuid.uuid4()),
            response_id=response_id,
            parent_run_id=parent.id,
            source="llm_smart",
            started_at=time.time(),
            status="pending",
            input={
                "prompt": invocation.arguments["prompt"],
                "visible_text": visible_text,
                "parent_run_id": parent.id,
            },
            limits={
                "max_recursion_depth": max_depth,
                "max_operations": child_plan.max_operations,
                "max_wall_time_s": child_plan.max_wall_time_s,
            },
            validation_passed=True,
            depth=child_depth,
            logical_call_location=invocation.operation_id,
            plan_source=child_plan.source,
            plan_api_version=child_plan.api_version,
            metadata={
                "model_id": resolved.model_id,
                "model_version": resolved.version,
            },
        )
        repository.save_execution_run(child)

        try:
            result = runtime.execute(
                child_plan,
                dict(child.input),
                execution=JavaScriptExecutionContext(
                    run_id=child.id,
                    response_id=response_id,
                    conversation_id=invocation.conversation_id,
                    planner_context=invocation.context,
                ),
            )
        except Exception as exc:
            artifacts.append(Artifact(
                id=str(uuid.uuid4()),
                conversation_id=invocation.conversation_id,
                kind="llm_smart_plan_failure",
                content={"run_id": child.id, "error": f"{type(exc).__name__}: {exc}"},
                provenance=provenance,
                created_at=time.time(),
            ))
            # Preserve the useful direct answer; signal plan failure structurally.
            return ToolResult(
                artifacts=artifacts,
                metadata={
                    "ok": True,
                    "text": visible_text,
                    "has_plan": True,
                    "child_run_id": child.id,
                    "plan_failed": True,
                },
                raw_output=raw_text,
            )

        artifacts.append(Artifact(
            id=str(uuid.uuid4()),
            conversation_id=invocation.conversation_id,
            kind="llm_smart_plan_result",
            content={"run_id": child.id, "result": result},
            provenance=provenance,
            created_at=time.time(),
        ))
        return ToolResult(
            artifacts=artifacts,
            metadata={
                "ok": True,
                "text": visible_text,
                "has_plan": True,
                "child_run_id": child.id,
                "result": result,
            },
            raw_output=raw_text,
        )

    return Tool(
        name="llm_smart",
        description="Ask an LLM for an answer and execute its bounded recursive JavaScript plan.",
        fn=invoke,
        config=ToolConfig(defaults={
            "purpose": "tool.llm_smart",
            "min_quality": 0.70,
            "allow_fallback": True,
            "max_recursion_depth": 2,
            "max_operations": 24,
            "max_parallelism": 4,
            "max_wall_time_s": 45,
        }),
        version="1",
    )
