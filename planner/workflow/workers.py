"""
Operation execution workers.

Workers dispatch an Operation to a registered tool, model adapter, evaluator,
or job handler. They produce typed artifacts and events. A worker must not
choose plans or mutate transcript history.

Public API:

class OperationWorker(Protocol):
    def execute(
        self,
        operation: Operation,
        *,
        context: PlannerContext,
        registry: Registry,
    ) -> ToolResult | Sequence[Artifact]: ...

class WorkerDispatcher:
    def execute_ready_operations(
        self,
        workflow: Workflow,
        operations: Sequence[Operation],
    ) -> list[Event]: ...

Caller:
- scheduler.py identifies readiness.
- synchronous responders may invoke workers inline.
- a future queue/worker service invokes the same API asynchronously.

Failures should be recorded structurally, with retry policy and output
visibility governed by plan/workflow policy.
"""
