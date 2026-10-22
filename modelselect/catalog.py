"""
- Fetch from `https://models.dev/models.json?type=all`
- Cache locally
- Refresh at most once per day unless `force=True`
- Return raw model metadata as a dict
"""

from __future__ import annotations

import json, time, urllib.request
from pathlib import Path
from typing import Callable, Mapping, Any


MODELS_DEV_URL = "https://models.dev/models.json?type=all"
ONE_DAY_S = 24 * 60 * 60


class ModelsDevCatalog:
    def __init__(self, cache_path: str | Path):
        self.cache_path = Path(cache_path)

    def load(self, *, force: bool = False) -> dict[str, Any]:
        if not force and self.cache_path.exists():
            age = time.time() - self.cache_path.stat().st_mtime
            if age < ONE_DAY_S:
                return json.loads(self.cache_path.read_text())

        try:
            request = urllib.request.Request(
                MODELS_DEV_URL,
                headers={
                    "User-Agent": "chatwrap-modelselect/0.1",
                    "Accept": "application/json",
                },
            )

            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))

            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(data, indent=2, sort_keys=True))
            return data

        except Exception:
            if self.cache_path.exists():
                return json.loads(self.cache_path.read_text())
            raise


def _capabilities(item: Mapping[str, Any]) -> list[str]:
    caps = []
    if item.get("tool_call"):
        caps.append("tool_call")
    if item.get("reasoning"):
        caps.append("reasoning")
    if "text" in item.get("modalities", {}).get("input", []):
        caps.append("text_input")
    if "text" in item.get("modalities", {}).get("output", []):
        caps.append("text_output")
    # Your JS plans need models that reliably emit code.
    if item.get("tool_call") or item.get("reasoning"):
        caps.append("javascript_planning")
    return caps


def _quality_prior(item: Mapping[str, Any]) -> float:
    scores = [
        float(b["score"])
        for b in item.get("benchmarks", [])
        if isinstance(b, Mapping) and isinstance(b.get("score"), (int, float))
    ]
    if not scores:
        return 0.5
    # Crude v1 normalization. Later: benchmark-specific calibration.
    return max(0.0, min(1.0, sum(scores) / len(scores) / 100.0))
