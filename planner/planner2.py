"""
Primary synchronous Planner facade.

This v1 implementation selects among explicitly registered plans, persists
response attribution before execution, and supports direct-model and
predeclared-tool responders.
"""

from __future__ import annotations

from dataclasses import replace
import time
import uuid
from typing import Any, Callable, Iterator, Mapping, Sequence

from .persistence import InMemoryRepository, PlannerRepository
from .registry import ModelAdapter, Registry
from .responders import (
    BaseResponder,
    LLMResponder,
    ParallelWebResponder,
    ResponderExecutionError,
    ToolUseResponder,
)
from .selection import PlanSelector
from .decision import ThreeWaySelector, query_features
from .types import (
    AsyncUpdate,
    FeedbackEvent,
    ModelSpec,
    PlanSpec,
    PlannerContext,
    Response,
    ResponseRecord,
    StreamResponse,
    ToolConfig,
    ToolSpec,
)
from .visualization import plan_dict, plan_text_graph


class Planner:
    """Synchronous facade over registered execution plans."""

    _shared_registry = Registry()

    @classmethod
    def register_model(
        cls,
        adapter: ModelAdapter,
        *,
        model_id: str,
        cost_per_million_tokens: float | None = None,
        quality_prior: float | None = None,
        version: str = "1",
    ) -> ModelSpec:
        return cls._shared_registry.register_model(
            adapter,
            model_id=model_id,
            cost_per_million_tokens=cost_per_million_tokens,
            quality_prior=quality_prior,
            version=version,
        )

    @classmethod
    def register_tool(
        cls,
        *,
        name: str,
        description: str,
        fn: Callable[..., Any],
        config: ToolConfig | Mapping[str, Any] | None = None,
        quality_prior: float | None = None,
        cost_estimate: float | None = None,
        version: str = "1",
    ) -> ToolSpec:
        return cls._shared_registry.register_tool(
            name=name,
            description=description,
            fn=fn,
            config=config,
            quality_prior=quality_prior,
            cost_estimate=cost_estimate,
            version=version,
        )

    @classmethod
    def register_plan(cls, plan: PlanSpec) -> PlanSpec:
        """Register an explicit bounded execution-plan variant."""
        return cls._shared_registry.register_plan(plan)

    def __init__(
        self,
        conversation_id: str,
        *,
        repository: PlannerRepository | None = None,
        registry: Registry | None = None,
        selector: PlanSelector | None = None,
    ) -> None:
        if not conversation_id:
            raise ValueError("conversation_id must be non-empty.")

        self.conversation_id = conversation_id
        self.repository = repository or InMemoryRepository()
        self.registry = registry or self._shared_registry
        self.selector = selector or ThreeWaySelector()
        self._current_plan: PlanSpec | None = None
        self._current_response_id: str | None = None

    def chat_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        context: PlannerContext | None = None,
    ) -> Response:
        request_context = self._request_context(messages, context, max_tokens)
        plan = self._select_plan(request_context)
        responder = self._responder_for(plan)

        record = responder.prepare(plan, request_context, max_tokens)
        self.repository.save_response_record(record)

        self._current_plan = plan
        self._current_response_id = record.response_id
        
        try:
            response = responder.chat_response(
                plan,
                request_context,
                self.registry,
                record=record,
                max_tokens=max_tokens,
            )
        except ResponderExecutionError as exc:
            self.repository.save_response_record(exc.record)
            raise
        except Exception as exc:
            self._mark_failed(record, exc)
            self.repository.save_response_record(record)
            raise

        self.repository.save_response_record(record)
        return response

    def stream_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        context: PlannerContext | None = None,
    ) -> StreamResponse:
        request_context = self._request_context(messages, context, max_tokens)
        plan = self._select_plan(request_context)
        responder = self._responder_for(plan)

        # Must occur before the stream provider is invoked or any chunk is shown.
        record = responder.prepare(plan, request_context, max_tokens)
        self.repository.save_response_record(record)

        self._current_plan = plan
        self._current_response_id = record.response_id

        try:
            response = responder.stream_response(
                plan,
                request_context,
                self.registry,
                record=record,
                max_tokens=max_tokens,
            )
        except ResponderExecutionError as exc:
            self.repository.save_response_record(exc.record)
            raise
        except Exception as exc:
            self._mark_failed(record, exc)
            self.repository.save_response_record(record)
            raise

        def persisted_chunks() -> Iterator[str]:
            try:
                yield from response.chunks
            except ResponderExecutionError as exc:
                # v1 deliberately does not retry. A later policy may retry only
                # if exc.record.visible_output_started is false.
                self.repository.save_response_record(exc.record)
                raise
            except Exception as exc:
                self._mark_failed(record, exc)
                self.repository.save_response_record(record)
                raise
            finally:
                if record.status == "streaming":
                    # Consumer closed the iterator before provider completion.
                    record.status = "cancelled"
                    record.completed_at = time.time()
                    record.latency_s = record.completed_at - record.started_at
                self.repository.save_response_record(record)

        return StreamResponse(
            id=response.id,
            chunks=persisted_chunks(),
            model=response.model,
        )

    def vote_up(self, response_id: str) -> None:
        self.feedback(response_id, kind="vote_up")

    def vote_down(self, response_id: str) -> None:
        self.feedback(response_id, kind="vote_down")

    def feedback(
        self,
        response_id: str,
        *,
        kind: str,
        value: Any = None,
    ) -> None:
        record = self.repository.get_response_record(response_id)
        if record is None:
            raise KeyError(f"Unknown response ID: {response_id!r}")

        event = FeedbackEvent(
            id=str(uuid.uuid4()),
            response_id=response_id,
            kind=kind,
            value=value,
            created_at=time.time(),
        )
        self.repository.append_feedback(event)

        if kind == "vote_up":
            record.satisfaction_outcome = "up"
            self.repository.save_response_record(record)
            if hasattr(self.selector, "observe"):
                self.selector.observe(record, positive=True)
        elif kind == "vote_down":
            record.satisfaction_outcome = "down"
            self.repository.save_response_record(record)
            if hasattr(self.selector, "observe"):
                self.selector.observe(record, positive=False)

        self.selector.update_weights(event)

    def poll(self) -> list[AsyncUpdate]:
        return []

    def ongoing(self) -> list[Any]:
        return []

    def async_status(self) -> dict[str, Any]:
        return {"count": 0, "operations": []}

    def explain(self, response_id: str) -> Mapping[str, Any]:
        record = self.repository.get_response_record(response_id)
        if record is None:
            raise KeyError(f"Unknown response ID: {response_id!r}")

        plan = self.registry.get_plan(record.plan_id, record.plan_version)
        return {
            "response_id": record.response_id,
            "plan_id": plan.plan_id,
            "plan_version": plan.version,
            "model": plan.model_id,
            "tools": [
                {
                    "name": binding.tool_name,
                    "version": binding.tool_version,
                    "config": dict(binding.config),
                }
                for binding in plan.tool_bindings
            ],
            "decision_features": list(record.decision_features),
            "execution_mode": plan.metadata.get("execution_mode", "direct"),
            "research_plan": getattr(record, "research_plan", None),
            "estimated_cost_usd": record.estimated_cost_usd,
            "observed_cost_usd": record.observed_cost_usd,
            "latency_s": record.latency_s,
            "status": record.status,
            "error": record.error,
        }

    def _request_context(
        self,
        messages: Sequence[Mapping[str, Any]],
        context: PlannerContext | None,
        max_tokens: int | None,
    ) -> PlannerContext:
        canonical_messages = [dict(message) for message in messages]

        if context is None:
            return PlannerContext(
                user_id_for_memory="",
                current_timestamp=time.time(),
                conversation_id=self.conversation_id,
                estimated_prompt_tokens=self._estimate_tokens(canonical_messages),
                preferred_completion_tokens=max_tokens,
                metadata={
                    "conversation_id": self.conversation_id,
                    "messages": canonical_messages,
                    "decision_features": query_features(canonical_messages),
                },
            )

        metadata = dict(context.metadata)
        metadata["conversation_id"] = self.conversation_id
        metadata["messages"] = canonical_messages
        metadata["decision_features"] = query_features(canonical_messages)

        return replace(
            context,
            conversation_id=self.conversation_id,
            estimated_prompt_tokens=(
                context.estimated_prompt_tokens
                or self._estimate_tokens(canonical_messages)
            ),
            preferred_completion_tokens=(
                context.preferred_completion_tokens or max_tokens
            ),
            metadata=metadata,
        )

    def _select_plan(self, context: PlannerContext) -> PlanSpec:
        prompt_tokens = context.estimated_prompt_tokens or 0
        candidates = []

        for plan in self.registry.eligible_plans(context):
            if not self._plan_allowed(plan, prompt_tokens):
                continue
            candidates.append(plan)

        if not candidates:
            raise RuntimeError("No eligible execution plans are available.")

        records: list[ResponseRecord] = []
        for plan in candidates:
            records.extend(
                self.repository.response_records_for_plan(
                    plan.plan_id,
                    plan.version,
                )
            )

        return self.selector.select_plan(context, candidates, records)

    def _plan_allowed(self, plan: PlanSpec, prompt_tokens: int) -> bool:
        if plan.model_id is None:
            return False

        if plan.risk_policy is not None:
            if (
                plan.risk_policy.min_quality is not None
                and (plan.quality_prior or 0.0) < plan.risk_policy.min_quality
            ):
                return False

            if plan.risk_policy.require_grounding and not plan.tool_bindings:
                return False

        try:
            return bool(self.registry.get_model(plan.model_id).adapter.allowed(prompt_tokens))
        except Exception:
            # Provider-health/availability checks must fail closed.
            return False

    def _responder_for(self, plan: PlanSpec) -> BaseResponder:
        if plan.model_id is None:
            raise ValueError(
                f"Plan {plan.plan_id!r}@{plan.version!r} has no model_id."
            )

        if plan.metadata.get("execution_mode") == "parallel":
            return ParallelWebResponder(
                message_builder=self._effective_messages,
                artifact_sink=self.repository.save_artifact,
            )

        if plan.tool_bindings:
            return ToolUseResponder(
                message_builder=self._effective_messages,
                artifact_sink=self.repository.save_artifact,
            )

        return LLMResponder(message_builder=self._effective_messages)

    @staticmethod
    def _effective_messages(
        plan: PlanSpec,
        context: PlannerContext,
    ) -> list[dict[str, Any]]:
        """
        Transitional context assembly.

        context.py will eventually add versioned memories, artifacts, source
        excerpts, output contracts, and provenance-aware internal instructions.
        """
        messages = context.metadata.get("messages", ())
        if not isinstance(messages, Sequence):
            raise TypeError("context.metadata['messages'] must be a sequence.")
        effective = [dict(message) for message in messages]
        if plan.template_id == "direct_with_plan":
            effective.insert(0, {
                "role": "system",
                "content": """Give the best immediate answer.

After the answer, append exactly one hidden machine-readable footer:
<!--RESEARCH_PLAN {"search_needed": false,
"queries": [], "reason": "...", "urgency": "none"} -->

Set search_needed=true only if current, externally verifiable, or
source-grounded research would materially improve the answer. If true,
provide at most three concise search queries. Never mention this footer
in the visible answer.""",
            })
            
        return effective

    @staticmethod
    def _estimate_tokens(value: Any) -> int:
        return BaseResponder._estimate_tokens(value)

    @staticmethod
    def _mark_failed(record: ResponseRecord, exc: Exception) -> None:
        record.status = "failed"
        record.completed_at = time.time()
        record.latency_s = record.completed_at - record.started_at
        record.error = f"{type(exc).__name__}: {exc}"

    def current_plan(self) -> Mapping[str, Any] | None:
        if self._current_plan is None:
            return None
        record = (
            self.repository.get_response_record(self._current_response_id)
            if self._current_response_id else None
        )
        return plan_dict(self._current_plan, record)

    def current_plan_text(self) -> str:
        if self._current_plan is None:
            return "No plan has been selected for this Planner instance."
        record = (
            self.repository.get_response_record(self._current_response_id)
            if self._current_response_id else None
        )
        return plan_text_graph(self._current_plan, record)
