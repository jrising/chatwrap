"""
Primary synchronous Planner facade.

This v1 implementation selects among explicitly registered plans, persists
response attribution before execution, and supports direct-model and
predeclared-tool responders.
"""

from __future__ import annotations

from dataclasses import replace
import time
import traceback
import uuid
from typing import Any, Callable, Iterator, Mapping, Sequence

from .persistence import InMemoryRepository, PlannerRepository
from ..adapters.types import ModelAdapter
from .registry import Registry
from .responders import (
    BaseResponder,
    LLMResponder,
    ResponderExecutionError,
    ToolUseResponder,
    JavaScriptPlanningResponder,
    WebRagJavaScriptResponder,
    ParallelDirectWebJavaScriptResponder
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
    ToolServices
)
from .visualization import plan_dict, plan_text_graph
from .javascript.runtime import JavaScriptRuntime
from .javascript.api import javascript_prompt
from ..modelselect.selector import ModelSelector
from ..modelselect.types import ResolvedModel
from .metrics import MetricsTracker
from .context import ContextAssembler
from .progress import emit_progress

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
            metadata: Mapping[str, Any] | None = None
    ) -> ModelSpec:
        return cls._shared_registry.register_model(
            adapter,
            model_id=model_id,
            cost_per_million_tokens=cost_per_million_tokens,
            quality_prior=quality_prior,
            version=version,
            metadata=metadata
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
            metadata: Mapping[str, Any] | None = None,
    ) -> ToolSpec:
        return cls._shared_registry.register_tool(
            name=name,
            description=description,
            fn=fn,
            config=config,
            quality_prior=quality_prior,
            cost_estimate=cost_estimate,
            version=version,
            metadata=metadata,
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
        model_selector: ModelSelector | None = None
    ) -> None:
        if not conversation_id:
            raise ValueError("conversation_id must be non-empty.")

        self.conversation_id = conversation_id
        self.repository = repository or InMemoryRepository()
        self.registry = registry or self._shared_registry
        self.model_selector = model_selector or ModelSelector(self.registry, self.repository)
        self.context_assembler = ContextAssembler(self.registry, self.repository)
        self.selector = selector or ThreeWaySelector()
        self._current_plan: PlanSpec | None = None
        self._current_response_id: str | None = None
        self.javascript_runtime = JavaScriptRuntime(self.registry, self.repository,
                                                    tool_services_factory=self.tool_services)

    def request_adapter(self, messages, max_tokens=None, **kwargs) -> ResolvedModel:
        return self.model_selector.resolve(
            messages=messages,
            max_tokens=max_tokens,
            **kwargs,
        )
    
    def _materialize_plan(
            self,
            plan: PlanSpec,
            context: PlannerContext,
            max_tokens: int | None,
    ) -> tuple[PlanSpec, ResolvedModel]:
        resolved = self._resolve_model_for_plan(plan, context, max_tokens)
        return replace(
            plan,
            model_id=resolved.model_id,
            model_version=resolved.version,
        ), resolved

    def chat_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        context: PlannerContext | None = None,
    ) -> Response:
        request_context = self._request_context(messages, context, max_tokens)
        plan, resolved = self._select_plan_with_model(request_context, max_tokens)
        emit_progress(
            request_context,
            phase="selected_plan",
            message=f"Selected {plan.plan_id}@{plan.version} using {resolved.model_id}@{resolved.version}",
            data={
                "plan_id": plan.plan_id,
                "plan_version": plan.version,
                "model_id": resolved.model_id,
                "model_version": resolved.version,
                "execution_mode": plan.metadata.get("execution_mode", "direct"),
            },
        )

        responder = self._responder_for(plan)

        record = responder.prepare(plan, request_context, max_tokens)
        record.artifact_ids.extend(
            request_context.metadata.get("context_artifact_ids", ())
        )

        context_tool_calls = int(
            request_context.metadata.get("context_tool_calls", 0)
        )
        metrics = MetricsTracker(record)
        for _ in range(context_tool_calls):
            metrics.add_tool_call()

        record.model_id = resolved.model_id
        record.model_version = resolved.version
        record.model_resolution = dict(resolved.decision)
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
                resolved_model=resolved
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
        plan, resolved = self._select_plan_with_model(request_context, max_tokens)
        emit_progress(
            request_context,
            phase="selected_plan",
            message=f"Selected {plan.plan_id}@{plan.version} using {resolved.model_id}@{resolved.version}",
            data={
                "plan_id": plan.plan_id,
                "plan_version": plan.version,
                "model_id": resolved.model_id,
                "model_version": resolved.version,
                "execution_mode": plan.metadata.get("execution_mode", "direct"),
            },
        )

        responder = self._responder_for(plan)

        # Must occur before the stream provider is invoked or any chunk is shown.
        record = responder.prepare(plan, request_context, max_tokens)
        record.artifact_ids.extend(
            request_context.metadata.get("context_artifact_ids", ())
        )

        context_tool_calls = int(
            request_context.metadata.get("context_tool_calls", 0)
        )
        metrics = MetricsTracker(record)
        for _ in range(context_tool_calls):
            metrics.add_tool_call()

        record.model_id = resolved.model_id
        record.model_version = resolved.version
        record.model_resolution = dict(resolved.decision)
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
                resolved_model=resolved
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
                    MetricsTracker(record).cancel()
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

        traces = self.repository.model_call_traces_for_response(response_id)
        outer = [
            trace for trace in traces
            if trace.purpose in {"outer_response", "javascript_synthesis"}
            and trace.status == "completed"
        ]
        if outer and kind in {"vote_up", "vote_down"}:
            trace = max(outer, key=lambda item: item.completed_at or item.started_at)
            trace.satisfaction_outcome = "up" if kind == "vote_up" else "down"
            self.repository.save_model_call_trace(trace)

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
        runs = self.repository.execution_runs_for_response(response_id)

        return {
            "response_id": record.response_id,
            "plan_id": plan.plan_id,
            "plan_version": plan.version,
            "model": {
                "id": record.model_id,
                "version": record.model_version,
                "resolution": dict(record.model_resolution),
            },
            "tools": [
                {
                    "name": binding.tool_name,
                    "version": binding.tool_version,
                    "config": dict(binding.config),
                }
                for binding in plan.tool_bindings
            ],
            "execution_runs": [
                {
                    "id": run.id,
                    "parent_run_id": run.parent_run_id,
                    "status": run.status,
                    "source": run.source,
                    "plan_source": run.plan_source,
                    "result": run.result,
                    "error": run.error,
                }
                for run in runs
            ],
            "decision_features": list(record.decision_features),
            "execution_mode": plan.metadata.get("execution_mode", "direct"),
            "research_plan": getattr(record, "research_plan", None),
            "estimated_cost_usd": record.metrics.estimated_cost_usd,
            "observed_cost_usd": record.metrics.observed_cost_usd,
            "latency_s": record.metrics.latency_s,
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
        return self.context_assembler.assemble(
            canonical_messages,
            conversation_id=self.conversation_id,
            context=context,
            max_tokens=max_tokens,
            decision_features=query_features(canonical_messages),
        )

    def _select_plan_with_model(
            self,
            context: PlannerContext,
            max_tokens: int | None,
    ) -> tuple[PlanSpec, ResolvedModel]:
        candidates: list[PlanSpec] = []
        resolutions: dict[tuple[str, str], ResolvedModel] = {}
        rejections: dict[str, str] = {}

        for plan in self.registry.eligible_plans(context):
            key = (plan.plan_id, plan.version)
            try:
                self._check_static_plan_policy(plan, context)
                resolutions[key] = self._resolve_model_for_plan(
                    plan, context, max_tokens
                )
                candidates.append(plan)
            except Exception as exc:
                rejections[f"{plan.plan_id}@{plan.version}"] = (
                    f"{type(exc).__name__}: {exc}"
                )

        if not candidates:
            raise RuntimeError(f"No eligible execution plans: {rejections}")

        records = [
            record
            for plan in candidates
            for record in self.repository.response_records_for_plan(
                    plan.plan_id, plan.version
            )
        ]

        selected = self.selector.select_plan(context, candidates, records)
        resolved = resolutions[(selected.plan_id, selected.version)]

        return replace(
            selected,
            model_id=resolved.model_id,
            model_version=resolved.version,
        ), resolved

    def _check_static_plan_policy(self, plan: PlanSpec, context: PlannerContext) -> bool:
        if plan.risk_policy is not None:
            if (
                    plan.risk_policy.min_quality is not None
                    and plan.quality_prior is not None
                    and plan.quality_prior < plan.risk_policy.min_quality
            ):
                return False
            if plan.risk_policy.require_grounding and not plan.tool_bindings:
                return False

        return True

    def _resolve_model_for_plan(
            self,
            plan: PlanSpec,
            context: PlannerContext,
            max_tokens: int | None,
    ) -> ResolvedModel:
        # Start with the plan's declared model-routing constraints.
        request = dict(plan.metadata.get("model_request", {}))

        # Caller/context policy supplies defaults; explicit plan constraints win.
        context_policy = context.metadata.get("model_policy", {})
        if context_policy is not None and not isinstance(context_policy, Mapping):
            raise TypeError("context.metadata['model_policy'] must be a mapping.")

        request = {
            **dict(context_policy or {}),
            **request,
        }
   
        # Fixed model plans constrain the router; generic plans do not.
        if plan.model_id is not None:
            request.setdefault("model_id", plan.model_id)
        if plan.model_version is not None:
            request.setdefault("model_version", plan.model_version)

        purpose = (
            request.pop("purpose", None)
            or f"plan:{plan.plan_id}@{plan.version}"
        )

        evidence_key = request.pop(
            "evidence_key",
            (
                f"{context.task_class or 'general'}:"
                f"{request.get('selection_profile', 'balanced')}"
            ),
        )

        benchmark_profile = request.pop(
            "benchmark_profile",
            context.task_class or "default",
        )

        if context.metadata.get("debug_model_selection", False):
            try:
                explanation = self.model_selector.explain(
                    messages=context.metadata["messages"],
                    max_tokens=max_tokens,
                    purpose=purpose,
                    evidence_key=evidence_key,
                    benchmark_profile=benchmark_profile,
                    **request)
                row = explanation.candidates[0]
                status = "OK" if row.allowed else f"REJECTED: {row.rejection_reason}"
                print(f"\n{row.model_id}@{row.version}  [{status}]")
                print(f"  score: {row.score:.4f}" if row.score is not None else "  score: n/a")
                for name, value in row.components.items():
                    print(f"  {name}: {value}")
            except Exception:
                traceback.print_exc()
        
        return self.model_selector.resolve(
            messages=context.metadata["messages"],
            max_tokens=max_tokens,
            purpose=purpose,
            evidence_key=evidence_key,
            benchmark_profile=benchmark_profile,
            **request,
        )

    def _responder_for(self, plan: PlanSpec) -> BaseResponder:
        if plan.model_id is None:
            raise ValueError(
                f"Plan {plan.plan_id!r}@{plan.version!r} has no model_id."
            )

        mode = plan.metadata.get("execution_mode")

        if mode == "web_rag_js":
            return WebRagJavaScriptResponder(
                runtime=self.javascript_runtime,
                repository=self.repository,
                model_selector=self.model_selector,
                message_builder=self._effective_messages,
                artifact_sink=self.repository.save_artifact,
            )

        if mode == "parallel_direct_web_js":
            return ParallelDirectWebJavaScriptResponder(
                runtime=self.javascript_runtime,
                repository=self.repository,
                model_selector=self.model_selector,
                message_builder=self._effective_messages,
                artifact_sink=self.repository.save_artifact,
            )

        if mode == "javascript_planning":
            return JavaScriptPlanningResponder(
                runtime=self.javascript_runtime,
                repository=self.repository,
                model_selector=self.model_selector,
                message_builder=self._effective_messages,
            )
        
        if plan.tool_bindings:
            return ToolUseResponder(
                message_builder=self._effective_messages,
                artifact_sink=self.repository.save_artifact,
                model_selector=self.model_selector,
            )

        return LLMResponder(message_builder=self._effective_messages,
                            model_selector=self.model_selector)

    def _effective_messages(
            self,
            plan: PlanSpec,
            context: PlannerContext,
            *,
            allow_javascript_plan: bool = True
    ) -> list[dict[str, Any]]:
        """
        Transitional context assembly.

        context.py will eventually add versioned memories, artifacts, source
        excerpts, output contracts, and provenance-aware internal instructions.
        """
        messages = context.metadata.get(
            "effective_messages",
            context.metadata.get("messages", ()),
        )
        if not isinstance(messages, Sequence):
            raise TypeError("context.metadata['messages'] must be a sequence.")
        effective = [dict(message) for message in messages]

        first_nonsystem = 0
        while first_nonsystem < len(effective):
            if effective[first_nonsystem]['role'] != 'system':
                break
            else:
                first_nonsystem += 1
        
        if plan.template_id == "direct_with_plan":
            effective.insert(first_nonsystem, {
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
        mode = plan.metadata.get("execution_mode")
        if allow_javascript_plan and mode in {"javascript_planning",
                                              "web_rag_js",
                                              "parallel_direct_web_js"}:
            effective.insert(first_nonsystem, {
                "role": "system",
                "content": javascript_prompt(self.registry, required=False),
            })
        if not allow_javascript_plan:
            effective.insert(first_nonsystem, {
                "role": "system",
                "content": (
                    "This is a final synthesis call after tool execution. "
                    "Answer the user using the provided execution results and evidence. "
                    "If more information is needed, state what is missing and ask the user "
                    "whether they want you to continue."
                ),
            })
            
        return effective

    @staticmethod
    def _estimate_tokens(value: Any) -> int:
        return BaseResponder._estimate_tokens(value)

    @staticmethod
    def _mark_failed(record: ResponseRecord, exc: Exception) -> None:
        MetricsTracker(record).fail(exc)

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

    def tool_services(self) -> ToolServices:
        return ToolServices(
            registry=self.registry,
            repository=self.repository,
            model_selector=self.model_selector,
            javascript_runtime=self.javascript_runtime,
        )
