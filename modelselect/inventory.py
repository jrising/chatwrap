"""
Joins:
- models.dev metadata
- available adapter factories
- local runtime model candidates
"""

from typing import Callable, Mapping, Any
from .catalog import ModelsDevCatalog, _quality_prior, _capabilities
from .artificial_analysis import ArtificialAnalysisCatalog
from .aa_match import resolve_aa_match
from .types import ModelCandidate, ModelMetadataOverrides
from .utils import _norm_model_key
from ..adapters.types import ModelAdapter

def _analysis_index(rows: list[dict]) -> dict[str, dict]:
    out = {}
    for row in rows:
        out[_norm_model_key(row.get("slug") or "")] = row
        out[_norm_model_key(row.get("name") or "")] = row
    return out

class ModelsDevInventory:
    def __init__(
            self,
            *,
            catalog: ModelsDevCatalog,
            adapter_factories: Mapping[str, Callable[[str, dict], object]],
            analysis_catalog: ArtificialAnalysisCatalog | None = None,
    ):
        self.catalog = catalog
        self.analysis_catalog = analysis_catalog
        self.adapter_factories = adapter_factories
        self._models = None

    def list_models(self) -> list[ModelCandidate]:
        if self._models is None:
            self._models = self._build()
        return list(self._models)

    def get_model(self, model_id: str, version: str | None = None) -> ModelCandidate:
        matches = [
            m for m in self.list_models()
            if m.model_id == model_id and (version is None or m.version == version)
        ]
        if not matches:
            raise KeyError(f"Unknown model: {model_id!r}@{version!r}")
        return matches[0]

    def refresh(self, *, force: bool = False) -> None:
        self.catalog.load(force=force)
        self._models = self._build()

    def _build(self) -> list[ModelCandidate]:
        rows = self.catalog.load()
        candidates = []

        analysis_rows = self.analysis_catalog.load() if self.analysis_catalog else []
        analysis_by_key = _analysis_index(analysis_rows)

        for model_id, row in rows.items():
            provider = model_id.split("/", 1)[0]
            factory = self.adapter_factories.get(provider)
            if factory is None:
                continue

            aa_match = resolve_aa_match(model_id=model_id, rows=analysis_rows)
            aa_metrics = aa_match.metrics

            pricing = aa_metrics.get("pricing") or {}
            performance = aa_metrics.get("performance") or {}
            evaluations = aa_metrics.get("evaluations") or {}

            adapter = factory(model_id, row)

            capabilities = set(_capabilities(row))
            metadata_overrides = ModelMetadataOverrides()
            if hasattr(adapter, "modelselect_overrides"):
                metadata_overrides = adapter.modelselect_overrides(
                    model_id=model_id,
                    catalog_row=row,
                )

            capabilities.update(metadata_overrides.add_capabilities)
            capabilities.difference_update(metadata_overrides.remove_capabilities)

            if metadata_overrides.disabled:
                capabilities.add("disabled")

            aa_quality = evaluations.get("artificial_analysis_intelligence_index")

            # Prefer a directly comparable AA intelligence measure when available.
            # Otherwise use the models.dev-derived prior.
            if aa_quality is not None:
                base_quality = float(aa_quality) / 100.0
                quality_source = "artificial_analysis_intelligence_index"
            else:
                base_quality = float(_quality_prior(row))
                quality_source = "models_dev"

            base_quality = max(0.0, min(0.95, base_quality))

            if metadata_overrides.quality_multiplier is not None:
                base_quality *= metadata_overrides.quality_multiplier

            # A catalog-only score must not make an unbenchmarked preview model
            # look frontier-grade. Models with models.dev or AA benchmarks remain
            # eligible to exceed this cap.
            has_benchmark_evidence = bool(row.get("benchmarks")) or bool(evaluations)
            if not has_benchmark_evidence:
                base_quality = min(base_quality, 0.80)

            quality_prior = max(0.0, min(0.95, base_quality))
                
            candidates.append(ModelCandidate(
                model_id=model_id,
                version=str(row.get("last_updated") or row.get("release_date") or "1"),
                adapter=adapter,
                quality_prior=quality_prior,
                input_cost_per_million_tokens=pricing.get("price_1m_input_tokens"),
                output_cost_per_million_tokens=pricing.get("price_1m_output_tokens"),
                metadata={
                    "source": "models.dev",
                    "provider": provider,
                    "name": row.get("name"),
                    "description": row.get("description"),
                    "knowledge": row.get("knowledge"),
                    "context_window": row.get("limit", {}).get("context"),
                    "max_output_tokens": row.get("limit", {}).get("output"),
                    "modalities": row.get("modalities", {}),
                    "supports_tools": bool(row.get("tool_call")),
                    "supports_reasoning": bool(row.get("reasoning")),
                    "benchmarks": row.get("benchmarks") or [],
                    "evaluations": evaluations,
                    "quality_source": quality_source,
                    "has_benchmark_evidence": has_benchmark_evidence,
                    "capabilities": _capabilities(row),
                    "artificial_analysis": aa_metrics,
                    "aa_match_kind": aa_match.kind,
                    "aa_match_confidence": aa_match.confidence,
                    "aa_source_slugs": aa_metrics.get("source_slugs", []),
                    "pricing_source": (
                        f"artificial_analysis_{aa_match.kind}"
                        if aa_match.kind != "none" else None
                    ),
                    "median_output_tokens_per_second": performance.get("median_output_tokens_per_second"),
                    "median_time_to_first_token_seconds": performance.get("median_time_to_first_token_seconds"),
                    "median_end_to_end_response_time_seconds": performance.get("median_end_to_end_response_time_seconds"),
                    "capabilities": sorted(capabilities),
                    "disabled": metadata_overrides.disabled,
                    "disabled_reason": metadata_overrides.disabled_reason,
                    **dict(metadata_overrides.metadata),
                },
            ))

        return candidates

