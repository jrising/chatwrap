"""
Event-to-state reducer.

The reducer creates durable, versioned conversation/project/user state from
append-only events and approved StatePatches. It never rewrites canonical
chat history.

Public API:

class StateReducer:
    def reduce(self, event: Event) -> None: ...
    def apply_patch(self, patch: StatePatch) -> None: ...
    def state_for(self, scope: str, target_id: str) -> Mapping[str, Any]: ...

Required safeguards:
- enforce patch scope and write policy;
- retain provenance/confidence;
- detect conflicting replacement patches;
- use review/proposal state for sensitive user-memory writes;
- make artifacts available to context.py only when eligible.

Caller:
- event consumers call `reduce(event)` after event-log persistence.
- context.py reads reduced state and ready artifacts.
"""
