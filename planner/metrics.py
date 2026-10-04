"""
Token, cost, latency, availability, and failure measurement.

All estimates are explicit and revisable. Observed provider usage should
eventually supersede static provider price estimates.

Public helpers:

def estimate_prompt_tokens(messages: Sequence[Mapping[str, Any]]) -> int: ...
def estimate_completion_tokens(max_tokens: int | None, plan: PlanSpec) -> int: ...
def estimate_plan_cost(plan: PlanSpec, prompt_tokens: int, completion_tokens: int) -> float | None: ...
def measure_latency() -> ContextManager[Callable[[], float]]: ...
def record_execution_metrics(record: ResponseRecord, ...) -> ResponseRecord: ...

Caller:
- selection.py uses estimates as soft cost/latency penalties.
- responders.py measures observed execution metrics.
- persistence.py stores metrics.
- evaluation.py uses failures/reliability statistics.
"""
