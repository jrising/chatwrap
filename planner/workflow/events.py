"""
Append-only workflow event definitions and event-log interface.

Events are the audit trail for planning, execution, retries, artifacts, state
updates, delivery decisions, and learning. State is derived from events rather
than silently mutated wherever practical.

Expected event kinds:
- workflow.created
- operation.ready / started / completed / failed / cancelled
- artifact.created
- state.patch.proposed / applied / rejected
- continuation.scheduled
- async.update.delivered
- feedback.recorded
- evaluation.completed

Public API:

@dataclass(frozen=True)
class Event:
    id: str
    kind: str
    timestamp: float
    conversation_id: str
    workflow_id: str | None
    operation_id: str | None
    payload: Mapping[str, Any]
    provenance: Provenance | None = None

class EventLog(Protocol):
    def append(self, event: Event) -> None: ...
    def read(self, conversation_id: str, after: str | None = None) -> list[Event]: ...

Caller:
- planner.py emits workflow/response lifecycle events.
- workers.py emits execution and artifact events.
- reducer.py and scheduler.py consume events.
- persistence.py implements EventLog or delegates it to infrastructure.
"""
