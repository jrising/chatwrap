"""
Durable storage interfaces and initial in-memory implementations.

Persistence is separated from planning so a local prototype can use in-memory
stores while production uses SQLite, Postgres, Redis, object storage, queues,
or event infrastructure.

Persist at minimum:
- registered model/tool/plan versions;
- response-to-plan attribution and feedback;
- quality, reliability, failure, cost, token, and latency evidence;
- artifacts, exact source excerpts, state patches, and async operations;
- conversation state, events, evaluation outcomes, and delivery records.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from threading import RLock
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .types import FeedbackEvent, ResponseRecord
from .types import Artifact, ExecutionRun, FeedbackEvent, ResponseRecord, StatePatch, ToolCallTrace
from ..modelselect.types import ModelCallTrace
from typing import TYPE_CHECKING

@runtime_checkable
class PlannerRepository(Protocol):
    """Persistence boundary for planner, workflow, context, and feedback code."""

    def save_response_record(self, record: ResponseRecord) -> None: ...
    def get_response_record(self, response_id: str) -> ResponseRecord | None: ...
    def save_execution_run(self, run: ExecutionRun) -> None: ...
    def get_execution_run(self, run_id: str) -> ExecutionRun | None: ...
    def execution_runs_for_response(self, response_id: str) -> list[ExecutionRun]: ...
    def append_feedback(self, event: FeedbackEvent) -> None: ...

    def save_model_call_trace(self, trace: ModelCallTrace) -> None: ...
    def model_call_traces_for_response(self, response_id: str) -> list[ModelCallTrace]: ...
    def model_call_traces_for_model(
            self, model_id: str, version: str, purpose: str
    ) -> list[ModelCallTrace]: ...

    def save_tool_call_trace(self, trace: ToolCallTrace) -> None: ...
    def tool_call_traces_for_run(self, run_id: str) -> list[ToolCallTrace]: ...


    def response_records_for_plan(
        self,
        plan_id: str,
        version: str,
    ) -> list[ResponseRecord]: ...

    def append_event(self, event: Event) -> None: ...
    def events_for_conversation(self, conversation_id: str) -> list[Event]: ...

    def get_state(self, scope: str, target_id: str) -> Mapping[str, Any]: ...
    def apply_state_patch(self, patch: StatePatch) -> None: ...

    def save_artifact(self, artifact: Artifact) -> None: ...
    def get_artifacts(
        self,
        conversation_id: str,
        *,
        artifact_ids: Sequence[str] | None = None,
        kind: str | None = None,
        status: str | None = "ready",
    ) -> list[Artifact]: ...

    def save_operation(self, operation: Operation) -> None: ...
    def get_operation(self, operation_id: str) -> Operation | None: ...


class InMemoryRepository:
    """
    Thread-safe development implementation.

    Returned records and values are deep-copied so callers cannot mutate
    repository state without an explicit repository write.
    """

    def __init__(self) -> None:
        self._lock = RLock()

        self._response_records: dict[str, ResponseRecord] = {}
        self._execution_runs: dict[str, ExecutionRun] = {}
        self._execution_run_ids_by_response: dict[str, list[str]] = defaultdict(list)
        
        self._feedback: list[FeedbackEvent] = []

        self._events_by_conversation: dict[str, list[Event]] = defaultdict(list)
        self._state: dict[tuple[str, str], dict[str, Any]] = {}

        self._artifacts: dict[str, Artifact] = {}
        self._artifact_ids_by_conversation: dict[str, list[str]] = defaultdict(list)

        self._operations: dict[str, Operation] = {}

        self._tool_call_traces: dict[str, ToolCallTrace] = {}
        self._trace_ids_by_run: dict[str, list[str]] = defaultdict(list)

        self._model_call_traces: dict[str, ModelCallTrace] = {}
        self._model_trace_ids_by_response: dict[str, list[str]] = defaultdict(list)
        
    def save_response_record(self, record: ResponseRecord) -> None:
        with self._lock:
            self._response_records[record.response_id] = deepcopy(record)

    def get_response_record(self, response_id: str) -> ResponseRecord | None:
        with self._lock:
            record = self._response_records.get(response_id)
            return deepcopy(record) if record is not None else None

    def save_execution_run(self, run: ExecutionRun) -> None:
        if not run.id:
            raise ValueError("Execution runs must include an id.")
        if not run.response_id:
            raise ValueError("Execution runs must include a response_id.")

        with self._lock:
            is_new = run.id not in self._execution_runs
            self._execution_runs[run.id] = deepcopy(run)

            if is_new:
                self._execution_run_ids_by_response[run.response_id].append(run.id)

    def get_execution_run(self, run_id: str) -> ExecutionRun | None:
        with self._lock:
            run = self._execution_runs.get(run_id)
            return deepcopy(run) if run is not None else None

    def execution_runs_for_response(self, response_id: str) -> list[ExecutionRun]:
        with self._lock:
            run_ids = self._execution_run_ids_by_response.get(response_id, ())
            return deepcopy([
                self._execution_runs[run_id]
                for run_id in run_ids
            ])
        
    def append_feedback(self, event: FeedbackEvent) -> None:
        with self._lock:
            self._feedback.append(deepcopy(event))

    def response_records_for_plan(
        self,
        plan_id: str,
        version: str,
    ) -> list[ResponseRecord]:
        with self._lock:
            records = [
                record
                for record in self._response_records.values()
                if record.plan_id == plan_id
                and _record_plan_version(record) == version
            ]
            return deepcopy(records)

    def append_event(self, event: Any) -> None:
        conversation_id = _conversation_id(event)
        if not conversation_id:
            raise ValueError("Events must include a conversation_id.")

        with self._lock:
            self._events_by_conversation[conversation_id].append(deepcopy(event))

    def events_for_conversation(self, conversation_id: str) -> list[Event]:
        with self._lock:
            return deepcopy(self._events_by_conversation.get(conversation_id, []))

    def get_state(self, scope: str, target_id: str) -> Mapping[str, Any]:
        with self._lock:
            return deepcopy(self._state.get((scope, target_id), {}))

    def apply_state_patch(self, patch: StatePatch) -> None:
        """
        Apply a small RFC-6902-compatible subset: add, replace, remove.

        StatePatch provenance and write_policy are retained by the event layer;
        this repository applies only the resulting state mutation.
        """
        key = (patch.scope, patch.target_id)

        with self._lock:
            state = deepcopy(self._state.get(key, {}))

            for operation in patch.patch:
                op = _patch_field(operation, "op")
                path = _patch_field(operation, "path")
                value = _patch_field(operation, "value", missing=True)

                if not isinstance(path, str) or not path.startswith("/"):
                    raise ValueError(f"Invalid JSON-patch path: {path!r}")

                _apply_json_patch_operation(state, op, path, value)

            self._state[key] = state

    def save_artifact(self, artifact: Artifact) -> None:
        artifact_id = _object_id(artifact)
        conversation_id = _conversation_id(artifact)

        if not artifact_id:
            raise ValueError("Artifacts must include an id.")
        if not conversation_id:
            raise ValueError("Artifacts must include a conversation_id.")

        with self._lock:
            is_new = artifact_id not in self._artifacts
            self._artifacts[artifact_id] = deepcopy(artifact)

            if is_new:
                self._artifact_ids_by_conversation[conversation_id].append(artifact_id)

    def get_artifacts(
        self,
        conversation_id: str,
        *,
        artifact_ids: Sequence[str] | None = None,
        kind: str | None = None,
        status: str | None = "ready",
    ) -> list[Artifact]:
        allowed_ids = set(artifact_ids) if artifact_ids is not None else None

        with self._lock:
            artifacts = []
            for artifact_id in self._artifact_ids_by_conversation.get(
                conversation_id, []
            ):
                artifact = self._artifacts[artifact_id]

                if allowed_ids is not None and artifact_id not in allowed_ids:
                    continue
                if kind is not None and getattr(artifact, "kind", None) != kind:
                    continue
                if status is not None and getattr(artifact, "status", None) != status:
                    continue

                artifacts.append(deepcopy(artifact))

            return artifacts

    def save_operation(self, operation: Any) -> None:
        operation_id = _object_id(operation)
        if not operation_id:
            raise ValueError("Operations must include an id.")

        with self._lock:
            self._operations[operation_id] = deepcopy(operation)

    def get_operation(self, operation_id: str) -> Any | None:
        with self._lock:
            operation = self._operations.get(operation_id)
            return deepcopy(operation) if operation is not None else None

    def save_tool_call_trace(self, trace: ToolCallTrace) -> None:
        if not trace.id or not trace.run_id:
            raise ValueError("Tool-call traces require id and run_id.")
        with self._lock:
            is_new = trace.id not in self._tool_call_traces
            self._tool_call_traces[trace.id] = deepcopy(trace)
            if is_new:
                self._trace_ids_by_run[trace.run_id].append(trace.id)

    def tool_call_traces_for_run(self, run_id: str) -> list[ToolCallTrace]:
        with self._lock:
            return deepcopy([
                self._tool_call_traces[trace_id]
                for trace_id in self._trace_ids_by_run.get(run_id, ())
            ])

    def save_model_call_trace(self, trace: ModelCallTrace) -> None:
        with self._lock:
            is_new = trace.id not in self._model_call_traces
            self._model_call_traces[trace.id] = deepcopy(trace)
            if is_new:
                self._model_trace_ids_by_response[trace.response_id].append(trace.id)

    def model_call_traces_for_response(self, response_id: str) -> list[ModelCallTrace]:
        with self._lock:
            return deepcopy([
                self._model_call_traces[trace_id]
                for trace_id in self._model_trace_ids_by_response.get(response_id, ())
            ])

    def model_call_traces_for_model(
            self, model_id: str, version: str, purpose: str,
    ) -> list[ModelCallTrace]:
        with self._lock:
            return deepcopy([
                trace for trace in self._model_call_traces.values()
                if (trace.model_id, trace.model_version, trace.purpose)
                == (model_id, version, purpose)
            ])


_MISSING = object()


def _record_plan_version(record: ResponseRecord) -> str | None:
    """Support the preferred plan_version field and early naming variants."""
    return (
        getattr(record, "plan_version", None)
        or getattr(record, "plan_version_id", None)
        or getattr(record, "version", None)
    )


def _object_id(value: Any) -> str | None:
    return (
        getattr(value, "id", None)
        or getattr(value, "response_id", None)
        or getattr(value, "artifact_id", None)
        or getattr(value, "operation_id", None)
    )

def _conversation_id(value: Any) -> str | None:
    conversation_id = getattr(value, "conversation_id", None)
    if conversation_id:
        return conversation_id
    metadata = getattr(value, "metadata", None)
    if isinstance(metadata, Mapping):
        candidate = metadata.get("conversation_id")
        return candidate if isinstance(candidate, str) and candidate else None
    return None

def _patch_field(operation: Any, field: str, *, missing: bool = False) -> Any:
    if isinstance(operation, Mapping):
        value = operation.get(field, _MISSING)
    else:
        value = getattr(operation, field, _MISSING)

    if value is _MISSING and not missing:
        raise ValueError(f"State patch operation lacks {field!r}.")
    return value


def _apply_json_patch_operation(
    document: dict[str, Any],
    op: str,
    path: str,
    value: Any,
) -> None:
    tokens = [
        token.replace("~1", "/").replace("~0", "~")
        for token in path.lstrip("/").split("/")
    ]

    if not tokens or tokens == [""]:
        raise ValueError("Patching the state document root is not supported.")

    parent: dict[str, Any] = document
    for token in tokens[:-1]:
        if token not in parent:
            if op == "add":
                parent[token] = {}
            else:
                raise KeyError(f"Patch path does not exist: {path!r}")

        if not isinstance(parent[token], dict):
            raise ValueError(f"Patch path parent is not an object: {path!r}")

        parent = parent[token]

    key = tokens[-1]

    if op == "add":
        parent[key] = deepcopy(value)
    elif op == "replace":
        if key not in parent:
            raise KeyError(f"Cannot replace missing path: {path!r}")
        parent[key] = deepcopy(value)
    elif op == "remove":
        if key not in parent:
            raise KeyError(f"Cannot remove missing path: {path!r}")
        del parent[key]
    else:
        raise ValueError(f"Unsupported state patch operation: {op!r}")

