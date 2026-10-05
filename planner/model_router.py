from __future__ import annotations

import math, random, time, uuid
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .types import ModelCallTrace
from .registry import ModelAdapter, Registry
from .persistence import PlannerRepository

@dataclass(frozen=True)
class ResolvedModel:
    model_id: str
    version: str
    adapter: ModelAdapter
    estimated_cost_usd: float | None
    estimated_latency_s: float | None
    score: float
    decision: Mapping[str, Any]


class ModelRouter:
    """Select one concrete registered model for a single invocation."""

    def __init__(self, registry: Registry, repository: PlannerRepository) -> None:
        self.registry = registry
        self.repository = repository
        self._evidence: dict[tuple[str, str, str], list[float]] = {}
        # key -> [successes, failures]

    def resolve(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int | None = None,
        model_id: str | None = None,
        model_version: str | None = None,
        min_quality: float | None = None,
        max_latency_s: float | None = None,
        max_cost_usd: float | None = None,
        required_capabilities: Sequence[str] = (),
        allow_fallback: bool = True,
        purpose: str = "default",
    ) -> ResolvedModel:
        prompt_tokens = max(1, len(str(messages)) // 4)
        completion_tokens = max_tokens or 512
        requested = (model_id, model_version)

        candidates = []
        for spec in self.registry.list_models():
            if model_id is not None and spec.model_id != model_id:
                continue
            if model_version is not None and spec.version != model_version:
                continue

            entry = self.registry.get_model(spec.model_id, spec.version)
            if not entry.adapter.allowed(prompt_tokens):
                continue

            capabilities = set(spec.metadata.get("capabilities", ()))
            if not set(required_capabilities).issubset(capabilities):
                continue
            if min_quality is not None and (spec.quality_prior or 0.0) < min_quality:
                continue

            baseline_cost = self._estimate_cost(
                entry.adapter,
                spec,
                prompt_tokens,
                completion_tokens,
            )

            traces = self.repository.model_call_traces_for_model(
                spec.model_id,
                spec.version,
                purpose,
            )

            successes = sum(trace.status == "completed" for trace in traces)
            failures = sum(trace.status == "failed" for trace in traces)

            # Beta(1, 1) prior. Replace with deterministic sampling if reproducibility matters.
            success_probability = random.betavariate(
                1.0 + successes,
                1.0 + failures,
            )

            latencies = [
                trace.latency_s
                for trace in traces
                if trace.latency_s is not None
            ]
            latency = (
                sum(latencies) / len(latencies)
                if latencies
                else spec.metadata.get("estimated_latency_s", 5.0)
            )

            historical_costs = [
                (
                    trace.observed_cost_usd
                    if trace.observed_cost_usd is not None
                    else trace.estimated_cost_usd
                )
                for trace in traces
                if (
                        trace.observed_cost_usd is not None
                        or trace.estimated_cost_usd is not None
                )
            ]
            cost = (
                sum(historical_costs) / len(historical_costs)
                if historical_costs
                else baseline_cost
            )

            if max_cost_usd is not None and cost is not None and cost > max_cost_usd:
                continue
            if max_latency_s is not None and latency is not None and latency > max_latency_s:
                continue

            score = (
                2.0 * success_probability
                + 1.0 * (spec.quality_prior or 0.5)
                - 100.0 * (cost or 0.0)
                - 0.1 * float(latency or 5.0)
            )

            candidates.append((score, spec, entry.adapter, cost, latency))

        if not candidates and model_id is not None and allow_fallback:
            return self.resolve(
                messages=messages,
                max_tokens=max_tokens,
                min_quality=min_quality,
                max_latency_s=max_latency_s,
                max_cost_usd=max_cost_usd,
                required_capabilities=required_capabilities,
                allow_fallback=False,
                purpose=purpose,
            )
        if not candidates:
            raise RuntimeError(f"No available model satisfies request {requested!r}.")

        score, spec, adapter, cost, latency = max(candidates, key=lambda item: item[0])
        return ResolvedModel(
            model_id=spec.model_id,
            version=spec.version,
            adapter=adapter,
            estimated_cost_usd=cost,
            estimated_latency_s=latency,
            score=score,
            decision={
                "purpose": purpose,
                "requested_model": model_id,
                "requested_version": model_version,
                "candidate_count": len(candidates),
                "score": score,
            },
        )

    def observe(
        self, resolved: ResolvedModel, *, purpose: str, success: bool
    ) -> None:
        key = (resolved.model_id, resolved.version, purpose)
        evidence = self._evidence.setdefault(key, [1.0, 1.0])
        evidence[0 if success else 1] += 1.0

    @staticmethod
    def _estimate_cost(adapter, spec, prompt_tokens, completion_tokens):
        if hasattr(adapter, "estimate_cost"):
            return adapter.estimate_cost(prompt_tokens, completion_tokens)
        if spec.cost_per_million_tokens is not None:
            return (
                (prompt_tokens + completion_tokens)
                * spec.cost_per_million_tokens / 1_000_000
            )
        return None

    def begin_call(
            self, *, response_id: str, resolved: ResolvedModel, purpose: str,
            prompt_tokens: int | None,
    ) -> ModelCallTrace:
        trace = ModelCallTrace(
            id=str(uuid.uuid4()),
            response_id=response_id,
            model_id=resolved.model_id,
            model_version=resolved.version,
            purpose=purpose,
            started_at=time.time(),
            status="running",
            prompt_tokens=prompt_tokens,
            estimated_cost_usd=resolved.estimated_cost_usd,
        )
        self.repository.save_model_call_trace(trace)
        return trace

    def finish_call(
            self, trace: ModelCallTrace, *, completion_tokens: int | None,
            observed_cost_usd: float | None = None, error: Exception | None = None,
    ) -> None:
        trace.completed_at = time.time()
        trace.latency_s = trace.completed_at - trace.started_at
        trace.completion_tokens = completion_tokens
        trace.observed_cost_usd = observed_cost_usd
        trace.status = "failed" if error else "completed"
        trace.error = None if error is None else f"{type(error).__name__}: {error}"
        self.repository.save_model_call_trace(trace)
