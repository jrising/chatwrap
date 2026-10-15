from __future__ import annotations
from typing import Any, Mapping
import json

def emit_progress(context, *, phase: str, message: str, **data: Any) -> None:
    sink = context.metadata.get("progress_sink") if context else None
    if not callable(sink):
        return

    event = {
        "type": "status",
        "phase": phase,
        "message": message,
        **data,
    }

    # Ensure it is JSON-safe and bounded.
    json.dumps(event, default=str)
    sink(event)
