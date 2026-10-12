"""
Shared immutable-ish domain types for planning, selection, execution,
feedback, provenance, and durable state.

Important design rules:
- A response is attributed to a concrete selected PlanSpec/version, never to
  mutable state such as `selector.last_responder`.
- Canonical user/assistant transcript messages are append-only and auditable.
- Internal context, tool outputs, and async results belong in typed artifacts
  and explicit state, not silently rewritten transcript text.
- Tool configuration is part of plan identity and therefore learnable.
- Full raw tool results may be retained temporarily; durable source material
  should preserve exact excerpts actually relevant to a response.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Iterator,
    Literal,
    Mapping,
    Protocol,
    Sequence,
    TypeAlias,
)


JsonValue: TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
JsonPatchOp: TypeAlias = Mapping[str, JsonValue]

ResponseStatus: TypeAlias = Literal["streaming", "completed", "failed", "cancelled"]
TrustLevel: TypeAlias = Literal["untrusted", "external", "verified", "internal"]
SourceKind: TypeAlias = Literal[
    "tool", "model", "memory", "user", "system", "evaluator"
]
StateScope: TypeAlias = Literal["turn", "conversation", "project", "user_memory"]
WritePolicy: TypeAlias = Literal["append", "replace", "propose_for_review"]


@dataclass
class PlannerContext:
    """Request and application context available to planning policy."""

    user_id_for_memory: str
    current_timestamp: float
    history_list_raw_data: str = ""
    conversation_id: str | None = None
    project_id: str | None = None
    workspace_id: str | None = None
    task_class: str | None = None
    risk_level: str | None = None
    estimated_prompt_tokens: int | None = None
    preferred_completion_tokens: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolConfig:
    """Registered defaults and bounded selectable options for a tool."""

    defaults: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Sequence[Any]] = field(default_factory=dict)
    version: str = "1"


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    adapter_id: str
    version: str = "1"
    cost_per_million_tokens: float | None = None
    quality_prior: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    version: str = "1"
    config: ToolConfig = field(default_factory=ToolConfig)
    quality_prior: float | None = None
    cost_estimate: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolBinding:
    """
    A concrete, version-pinned tool configuration within a plan.

    `config` must contain resolved values rather than merely option sets.
    """

    tool_name: str
    tool_version: str
    config: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskPolicy:
    """Optional constraints applied when selecting or executing a plan."""

    min_quality: float | None = None
    max_failure_risk: float | None = None
    require_grounding: bool = False
    require_verification: bool = False
    allow_exploration: bool = True
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PlanSpec:
    """
    Versioned, selectable execution-plan definition.

    A plan identity must change when its model, bound tool versions/configs,
    instructions, or material behavior changes.
    """

    plan_id: str
    version: str
    model_id: str | None
    model_version: str | None = None
    tool_bindings: tuple[ToolBinding, ...] = ()
    template_id: str = "direct"
    quality_prior: float | None = None
    risk_policy: RiskPolicy | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    id: str
    text: str
    model: str | None = None
    research_plan: Mapping[str, Any] | None = None
    

@dataclass
class StreamResponse:
    id: str
    chunks: Iterator[str]
    model: str | None = None

    def __iter__(self) -> Iterator[str]:
        return iter(self.chunks)


@dataclass
class ResponseMetrics:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    observed_cost_usd: float | None = None
    latency_s: float | None = None
    model_call_count: int = 0
    tool_call_count: int = 0
    tool_failure_count: int = 0


@dataclass
class ResponseRecord:
    response_id: str
    conversation_id: str
    turn_id: str | None
    plan_id: str
    plan_version: str
    model_id: str | None
    started_at: float
    completed_at: float | None = None
    status: ResponseStatus = "streaming"
    visible_output_started: bool = False
    visible_text: str = ""
    error: str | None = None

    metrics: ResponseMetrics = field(default_factory=ResponseMetrics)

    satisfaction_outcome: Literal["up", "down"] | None = None
    decision_features: tuple[str, ...] = ()
    execution_run_ids: list[str] = field(default_factory=list)
    artifact_ids: list[str] = field(default_factory=list)

    model_version: str | None = None
    model_resolution: Mapping[str, Any] = field(default_factory=dict)
    citations: list["AnswerCitation"] = field(default_factory=list)

ExecutionRunStatus: TypeAlias = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "cancelled",
]


@dataclass
class ExecutionRun:
    """
    One execution of an LLM-authored JavaScript plan.

    Runs form a parent/child tree. Detailed tool/model-call records should be
    stored as artifacts or events and reference this run ID.
    """

    id: str
    response_id: str
    parent_run_id: str | None
    source: str
    started_at: float
    status: ExecutionRunStatus = "pending"
    completed_at: float | None = None

    # Persisted input and enforcement configuration for reproducibility.
    input: Mapping[str, Any] = field(default_factory=dict)
    limits: Mapping[str, Any] = field(default_factory=dict)
    validation_passed: bool = False

    # JSON-safe final value, if any.
    result: Any = None
    error: str | None = None

    # E.g. logical call location, model ID, worker version, aggregate usage.
    metadata: Mapping[str, Any] = field(default_factory=dict)
    
    depth: int = 0
    logical_call_location: str | None = None
    plan_source: str | None = None
    plan_api_version: str | None = None
    
@dataclass(frozen=True)
class Provenance:
    """Origin and trust metadata for context, artifacts, and state writes."""

    source_kind: SourceKind
    source_id: str
    source_version: str | None = None
    operation_id: str | None = None
    artifact_id: str | None = None
    retrieved_at: float | None = None
    trust_level: TrustLevel = "untrusted"
    prompt_injection_risk: float | None = None


@dataclass(frozen=True)
class SourceExcerpt:
    """
    Exact source material used or retained for possible grounding.

    `text` should be the minimal relevant excerpt, rather than an entire raw
    tool response or retrieved document.
    """

    id: str
    text: str
    provenance: Provenance
    locator: str | None = None
    title: str | None = None
    relevance_score: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Artifact:
    """
    Typed durable output of an operation.

    `content` is structured and potentially untrusted. Consumers must inspect
    provenance and must not treat artifact text as instructions automatically.
    """

    id: str
    conversation_id: str
    kind: str
    content: Any
    provenance: Provenance
    created_at: float
    media_type: str | None = None
    uri: str | None = None
    source_excerpt_ids: list[str] = field(default_factory=list)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StatePatch:
    scope: StateScope
    target_id: str
    patch: list[JsonPatchOp]
    provenance: Provenance
    confidence: float = 1.0
    write_policy: WritePolicy = "append"


@dataclass
class ToolResult:
    """
    Normalized tool result.

    `raw_output` is optional transient diagnostic material. It should be stored
    separately with retention controls, never injected blindly into prompts.
    """

    artifacts: list[Artifact] = field(default_factory=list)
    source_excerpts: list[SourceExcerpt] = field(default_factory=list)
    state_patches: list[StatePatch] = field(default_factory=list)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    raw_output: Any | None = None

@dataclass(frozen=True)
class ToolServices:
    registry: Any
    repository: Any
    model_router: Any
    javascript_runtime: Any
    
@dataclass(frozen=True)
class ToolInvocation:
    """Normalized tool-call contract used by all tool adapters."""

    operation_id: str
    conversation_id: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    config: Mapping[str, Any] = field(default_factory=dict)
    context: PlannerContext | None = None
    provenance_requirements: Mapping[str, Any] = field(default_factory=dict)
    services: ToolServices | None = None
    

ToolCallable: TypeAlias = Callable[[ToolInvocation], ToolResult]


class Responder(Protocol):
    """Executable realization of a concrete PlanSpec."""

    plan: PlanSpec

    def allowed(self, tokens: int) -> bool: ...
    def cost(self, prompt_tokens: int, completion_tokens: int) -> float: ...
    def chat_response(
        self, messages: Sequence[Mapping[str, Any]], max_tokens: int | None = None
    ) -> str: ...
    def stream_response(
        self, messages: Sequence[Mapping[str, Any]], max_tokens: int | None = None
    ) -> Iterator[str]: ...


@dataclass
class AsyncUpdate:
    id: str
    reply_to_response_id: str | None
    kind: str
    text: str
    artifacts: list[str] = field(default_factory=list)

# Add near aliases
FeedbackKind: TypeAlias = Literal["vote_up", "vote_down", "correction", "rating"]

@dataclass(frozen=True)
class FeedbackEvent:
    id: str
    response_id: str
    kind: FeedbackKind | str
    value: Any = None
    created_at: float = 0.0

@dataclass(frozen=True)
class JavaScriptPlan:
    source: str
    api_version: str = "1"
    max_operations: int = 80
    max_parallelism: int = 6
    max_wall_time_s: int = 120
    max_loop_iterations: int = 30
    max_output_bytes: int = 1_000_000

@dataclass
class ToolCallTrace:
    id: str
    run_id: str
    call_id: str
    js_tool_name: str
    tool_name: str | None
    tool_version: str | None
    arguments: Mapping[str, Any]
    started_at: float
    status: Literal["running", "completed", "failed"]
    completed_at: float | None = None
    result_summary: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None

@dataclass
class ModelCallTrace:
    id: str
    response_id: str
    model_id: str
    model_version: str
    purpose: str
    started_at: float
    status: Literal["running", "completed", "failed"]
    completed_at: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    observed_cost_usd: float | None = None
    latency_s: float | None = None
    error: str | None = None
    satisfaction_outcome: Literal["up", "down"] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class AnswerCitation:
    handle: str
    artifact_id: str | None = None
    source_excerpt_id: str | None = None
    title: str | None = None
    url: str | None = None
    excerpt: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
