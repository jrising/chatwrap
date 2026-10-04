"""
Concrete implementation of `adapters.base.ModelAdapter` for one provider.

This file translates normalized message structures, max_tokens, streaming
events, errors, token accounting, and provider health into the base protocol.

Public constructor template:

class OpenAIAdapter:
    def __init__(self, client: Any, provider_model_name: str, ...): ...
    def chat_response(self, messages, max_tokens=None) -> str: ...
    def stream_response(self, messages, max_tokens=None) -> Iterator[str]: ...
    def allowed(self, tokens: int) -> bool: ...
    def estimate_cost(self, prompt_tokens, completion_tokens) -> float | None: ...

Caller: registry.py registers the adapter through:
    Planner.register_model(adapter, model_id=..., cost_per_million_tokens=...)

This module must not contain task policy, tool selection, persistence policy,
or durable user-memory logic.
"""
