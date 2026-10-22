from typing import Any, Mapping, Protocol

class ModelAdapter(Protocol):
    """Minimum model-adapter surface required by registered models."""

    def chat_response(
        self,
        messages: list[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str: ...

    def stream_response(
        self,
        messages: list[Mapping[str, Any]],
        max_tokens: int | None = None,
    ): ...

    def allowed(self, tokens: int) -> bool: ...
