from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Literal, Protocol

from ..adapters.types import ModelAdapter

@dataclass
class ModelCallTrace:
    id: str
    response_id: str
    model_id: str
    model_version: str
    purpose: str
    started_at: float
    status: Literal["running", "completed", "failed"]
    completed_at: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    estimated_cost_usd: float | None = None
    observed_cost_usd: float | None = None
    latency_s: float | None = None
    error: str | None = None
    satisfaction_outcome: Literal["up", "down"] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


class ModelEvidenceStore(Protocol):
    def save_model_call_trace(self, trace: ModelCallTrace) -> None: ...

    def model_call_traces_for_response(
        self,
        response_id: str,
    ) -> list[ModelCallTrace]: ...

    def model_call_traces_for_model(
        self,
        model_id: str,
        model_version: str,
        purpose: str,
    ) -> list[ModelCallTrace]: ...


@dataclass(frozen=True)
class ResolvedModel:
    model_id: str
    version: str
    adapter: ModelAdapter
    estimated_cost_usd: float | None
    estimated_latency_s: float | None
    score: float
    decision: Mapping[str, Any]


@dataclass(frozen=True)
class ModelCandidate:
    model_id: str
    version: str
    adapter: ModelAdapter
    quality_prior: float | None = None
    cost_per_million_tokens: float | None = None
    input_cost_per_million_tokens: float | None = None
    output_cost_per_million_tokens: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class CandidateExplanation:
    model_id: str
    version: str
    allowed: bool
    rejection_reason: str | None
    score: float | None
    components: Mapping[str, Any]


@dataclass(frozen=True)
class SelectionExplanation:
    selected: ResolvedModel
    candidates: list[CandidateExplanation]
    rejections: list[CandidateExplanation]


@dataclass(frozen=True)
class ModelMetadataOverrides:
    add_capabilities: tuple[str, ...] = ()
    remove_capabilities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    quality_multiplier: float | None = None
    disabled: bool = False
    disabled_reason: str | None = None


class ModelMetadataProvider(Protocol):
    def modelselect_overrides(
        self,
        *,
        model_id: str,
        catalog_row: Mapping[str, Any],
    ) -> ModelMetadataOverrides: ...

