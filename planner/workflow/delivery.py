"""
Async result delivery policy and user-visible update creation.

Every completed operation may update durable state. Only explicitly eligible
results may create visible assistant messages. Do not generate noisy progress
messages or silently revise earlier answers.

Public API:

class DeliveryService:
    def consider_delivery(
        self,
        workflow: Workflow,
        artifacts: Sequence[Artifact],
        *,
        original_response_id: str | None,
    ) -> AsyncUpdate | None:
        '''
        Apply DeliveryPolicy: never, on_material_result, on_completion,
        on_user_request, or digest. Enforce opt-in, quiet hours, materiality,
        and max-update limits.
        '''
        ...

    def deliver(self, update: AsyncUpdate) -> None: ...

Visible updates must:
- be ordinary new assistant messages;
- identify their relation to the originating turn/response;
- identify correction or supersession where applicable;
- preserve links to operations and artifacts;
- explain why delivery occurred.

Caller:
- workers/scheduler call `consider_delivery` after results are persisted.
- async_api.py exposes delivered-but-unread updates through `poll()`.
"""
