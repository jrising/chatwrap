"""
Workflow-DAG domain types.

A Plan is intended policy. An Operation is an executable unit. An Artifact is
durable output. Dependencies define readiness. Continuations run after needed
artifacts resolve. Subscriptions/watch rules react to future events.

Expected types:

@dataclass
class Operation:
    id: str
    workflow_id: str
    kind: str                 # model_call, tool_call, evaluator, job
    status: Literal["pending", "ready", "running", "completed", "failed", "cancelled"]
    plan_id: str | None
    input: Mapping[str, Any]
    dependency_ids: list[str]
    artifact_ids: list[str]
    created_at: float
    started_at: float | None = None
    completed_at: float | None = None
    error: str | None = None
    retry_count: int = 0

@dataclass
class Artifact:
    id: str
    conversation_id: str
    operation_id: str
    kind: str                 # source_bundle, retrieval, draft, code_result, image, ...
    content: Any
    provenance: Provenance
    created_at: float
    expires_at: float | None = None
    durable: bool = True

@dataclass
class SourceExcerpt:
    id: str
    artifact_id: str
    text: str
    source_locator: str | None
    relevance_score: float | None
    provenance: Provenance

@dataclass
class Workflow:
    id: str
    conversation_id: str
    originating_turn_id: str | None
    plan: PlanSpec
    operations: dict[str, Operation]
    delivery_policy: DeliveryPolicy

@dataclass
class StatePatch:
    scope: Literal["turn", "conversation", "project", "user_memory"]
    target_id: str
    patch: list[JsonPatchOp]
    provenance: Provenance
    confidence: float
    write_policy: Literal["append", "replace", "propose_for_review"]

@dataclass
class DeliveryPolicy:
    mode: Literal["never", "on_material_result", "on_completion",
                  "on_user_request", "digest"]
    materiality_threshold: float = 0.0
    quiet_hours: Any | None = None
    require_user_opt_in: bool = False
    max_updates_per_conversation: int = 1

Caller:
- plans.py or responders.py creates a Workflow from a selected PlanSpec.
- scheduler.py identifies runnable operations.
- workers.py executes operations and emits artifacts/events.
- reducer.py applies state patches.
- delivery.py turns eligible artifacts into user-visible updates.
"""
