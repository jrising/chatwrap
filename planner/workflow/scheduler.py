"""
Workflow DAG readiness and continuation scheduling.

The scheduler determines which operations can begin based on completed
dependencies. Independent operations should run concurrently where supported;
it must not impose a serial model-tool loop when the selected plan already
knows necessary work.

Public API:

class WorkflowScheduler:
    def create_workflow(
        self,
        plan: PlanSpec,
        context: PlannerContext,
        strategy: Literal["wait", "provisional", "deferred"],
    ) -> Workflow: ...

    def runnable_operations(self, workflow: Workflow) -> list[Operation]:
        '''
        Return pending operations whose required artifact/operation
        dependencies are completed successfully.
        '''
        ...

    def mark_completed(
        self,
        workflow_id: str,
        operation_id: str,
        artifacts: Sequence[Artifact],
        patches: Sequence[StatePatch],
    ) -> list[Operation]: ...

    def schedule_continuations(self, event: Event) -> list[Operation]: ...

Caller:
- responders.py uses it for synchronous execution of small workflows.
- background workers use it for deferred/provisional workflows.
- workers.py receives runnable operations from it.
- it emits scheduling events through events.py.
"""
