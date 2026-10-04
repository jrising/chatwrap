"""
Primary synchronous Planner facade and drop-in replacement for the existing API.

Planner coordinates registration, context assembly, candidate plan generation,
selection, response execution, response attribution, feedback, and the
forward-compatible async polling API.

The public application interface remains synchronous:

class Planner:
    @classmethod
    def register_model(
        cls,
        adapter: ModelAdapter,
        *,
        model_id: str,
        cost_per_million_tokens: float | None = None,
        quality_prior: float | None = None,
        version: str = "1",
    ) -> ModelSpec: ...

    @classmethod
    def register_tool(
        cls,
        name: str,
        description: str,
        fn: Callable,
        config: ToolConfig | Mapping[str, Any],
        quality_prior: float | None = None,
        cost_estimate: float | None = None,
        version: str = "1",
    ) -> ToolSpec: ...

    def __init__(
        self,
        conversation_id: str,
        *,
        repository: PlannerRepository | None = None,
        registry: Registry | None = None,
        selector: PlanSelector | None = None,
    ): ...

    def chat_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        context: PlannerContext | None = None,
    ) -> Response: ...

    def stream_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        context: PlannerContext | None = None,
    ) -> StreamResponse: ...

    def vote_up(self, response_id: str) -> None: ...
    def vote_down(self, response_id: str) -> None: ...
    def feedback(self, response_id: str, *, kind: str, value: Any = None) -> None: ...

    def poll(self) -> list[AsyncUpdate]: ...
    def ongoing(self) -> list[Any]: ...
    def async_status(self) -> dict[str, Any]: ...

    def explain(self, response_id: str) -> Mapping[str, Any]: ...

Required synchronous request flow:
1. Validate/assemble PlannerContext.
2. Generate bounded eligible PlanSpecs from explicit templates.
3. Select a plan using PlanSelector.
4. Create and persist a ResponseRecord before execution/streaming.
5. Execute the relevant Responder.
6. Persist final metrics, artifacts, and failures.
7. Return Response or StreamResponse.

`stream_response` requirements:
- allocate response ID before first yielded chunk;
- set visible_output_started after first non-empty visible chunk;
- record final metrics when exhausted or failed;
- only retry before visible output, never silently after it.

Compatibility:
- accepts the legacy `context` argument;
- supports current `Planner.register_tool(**calculator_info)` usage;
- initial async methods may return empty structures.
"""

import random, uuid
from dataclasses import dataclass
from typing import Any, Callable
from .. import selector, openaigpt

@dataclass
class PlannerContext:
    user_id_for_memory: str
    current_timestamp: float
    history_list_raw_data: str = ""

@dataclass
class Response:
    id: str
    text: str
    model: str | None = None

@dataclass
class StreamResponse:
    id: str
    chunks: object          # Iterator[str]
    model: str | None = None

    def __iter__(self):
        return iter(self.chunks)

@dataclass
class Tool:
    name: str
    description: str
    fn: Callable
    config: dict[str, Any]
    quality_prior: float | None = None
    cost_estimate: float | None = None
    
class Planner:
    tools: dict[str, Tool] = {}

    @classmethod
    def register_tool(
        cls,
        name: str,
        description: str,
        fn: Callable,
        config: dict[str, Any],
        quality_prior: float | None = None,
        cost_estimate: float | None = None,
    ):
        cls.tools[name] = Tool(
            name=name,
            description=description,
            fn=fn,
            config=config,
            quality_prior=quality_prior,
            cost_estimate=cost_estimate,
        )
    
    def __init__(self, conversation_id):
        self.conversation_id = conversation_id
        self.selector = selector.BayesSelector([openaigpt])
        self.response_responders = {}

    def stream_response(self, messages, max_tokens=None, context=None):
        chunks = self.selector.stream_response(messages, max_tokens=max_tokens)

        response_id = str(uuid.uuid4())
        responder = self.selector.last_responder
        self.response_responders[response_id] = responder

        return StreamResponse(response_id, chunks, str(responder))

    def vote_up(self, response_id):
        responder = self.response_responders.get(response_id)
        if responder is not None:
            self.selector.successes[responder] += 1

    def vote_down(self, response_id):
        responder = self.response_responders.get(response_id)
        if responder is not None:
            self.selector.failures[responder] += 1

    # Forward-compatible async API: no background tasks in v1.
    def poll(self):
        return []

    def ongoing(self):
        return []

    def async_status(self):
        return {
            "count": 0,
            "operations": [],
        }
