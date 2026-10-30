from __future__ import annotations

import sys, json
from typing import Any, Iterator, Mapping, Sequence


class DebugAdapter:
    """Wrapper adapter that logs inputs, responses, and streamed chunks to stdout."""

    def __init__(self, inner_adapter: Any, prefix: str = "[DEBUG]") -> None:
        self.inner_adapter = inner_adapter
        self.prefix = prefix

    def _log(self, title: str, content: Any) -> None:
        print(f"\n{self.prefix} === {title} ===", file=sys.stderr)
        print(content, file=sys.stderr)
        print(f"{self.prefix} ===================\n", file=sys.stderr)

    def chat_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str:
        self._log("CHAT REQUEST MESSAGES", json.dumps(messages, indent=4))
        response = self.inner_adapter.chat_response(messages, max_tokens=max_tokens)
        self._log("CHAT RESPONSE", response)
        return response

    def stream_response(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        self._log("STREAM REQUEST MESSAGES", json.dumps(messages, indent=4))
        print(f"\n{self.prefix} === STREAM CHUNKS START ===", file=sys.stderr)

        try:
            for chunk in self.inner_adapter.stream_response(messages, max_tokens=max_tokens):
                print(chunk, end="", flush=True, file=sys.stderr)
                yield chunk
        finally:
            print(f"\n{self.prefix} === STREAM CHUNKS END ===\n", file=sys.stderr)

    def chat_response_nobudget(
        self,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
    ) -> str:
        self._log("CHAT REQUEST (NO BUDGET) MESSAGES", json.dumps(messages, indent=4))
        if hasattr(self.inner_adapter, "chat_response_nobudget"):
            response = self.inner_adapter.chat_response_nobudget(messages, max_tokens=max_tokens)
        else:
            response = self.inner_adapter.chat_response(messages, max_tokens=max_tokens)
        self._log("CHAT RESPONSE (NO BUDGET)", response)
        return response

    def allowed(self, tokens: int) -> bool:
        if hasattr(self.inner_adapter, "allowed"):
            return self.inner_adapter.allowed(tokens)
        return True

    def estimate_cost(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        if hasattr(self.inner_adapter, "estimate_cost"):
            return self.inner_adapter.estimate_cost(prompt_tokens, completion_tokens)
        return None

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        return self.estimate_cost(prompt_tokens, completion_tokens)

    def modelselect_overrides(self, *, model_id: str, catalog_row: Any) -> Any:
        if hasattr(self.inner_adapter, "modelselect_overrides"):
            return self.inner_adapter.modelselect_overrides(model_id=model_id, catalog_row=catalog_row)
        return None

    def __getattr__(self, name: str) -> Any:
        # Delegate any other provider-specific attributes or properties transparently.
        return getattr(self.inner_adapter, name)
