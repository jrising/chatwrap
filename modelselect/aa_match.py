from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import median
from typing import Any, Mapping, Sequence
from .utils import _norm_model_key

_CONFIG_RE = re.compile(r"\s*\(([^)]+)\)\s*$")


@dataclass(frozen=True)
class AAMatch:
    kind: str                    # "exact", "family", or "none"
    confidence: float            # 1.0 exact; lower for a family prior
    rows: tuple[Mapping[str, Any], ...]
    metrics: Mapping[str, Any]


def _base_name(row: Mapping[str, Any]) -> str:
    """Normalized model family name, stripping a display-name config suffix."""
    name = str(row.get("name") or row.get("slug") or "")
    return _norm_model_key(_CONFIG_RE.sub("", name))


def _configuration_label(row: Mapping[str, Any]) -> str | None:
    """E.g., '(Max)' -> 'max'; generic rather than provider/model-specific."""
    match = _CONFIG_RE.search(str(row.get("name") or ""))
    return _norm_model_key(match.group(1)) if match else None


def _numeric_median(values: Sequence[Any]) -> float | None:
    numeric = [float(x) for x in values if isinstance(x, (int, float))]
    return float(median(numeric)) if numeric else None


def resolve_aa_match(
    *,
    model_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> AAMatch:
    target = _norm_model_key(model_id)

    # An exact slug is only safe when its display name does not identify a
    # specific inference configuration such as "(Max)".
    exact = [
        row for row in rows
        if _norm_model_key(str(row.get("slug") or "")) == target
        and _configuration_label(row) is None
    ]
    if len(exact) == 1:
        return AAMatch(
            kind="exact",
            confidence=1.0,
            rows=(exact[0],),
            metrics=_aggregate(exact, kind="exact"),
        )

    # "GPT-5.6 Terra (Max)" etc. belong to the same generic family.
    family = [row for row in rows if _base_name(row) == target]
    if family:
        return AAMatch(
            kind="family",
            confidence=0.35,
            rows=tuple(family),
            metrics=_aggregate(family, kind="family"),
        )

    return AAMatch(kind="none", confidence=0.0, rows=(), metrics={})


def _aggregate(rows: Sequence[Mapping[str, Any]], *, kind: str) -> dict[str, Any]:
    """Cold-start priors only; do not present family aggregates as measurements."""
    performance_keys = (
        "median_end_to_end_response_time_seconds",
        "median_output_tokens_per_second",
        "median_time_to_first_token_seconds",
    )
    pricing_keys = (
        "price_1m_input_tokens",
        "price_1m_output_tokens",
        "price_1m_cache_hit_tokens",
        "price_1m_cache_write_tokens",
    )

    performance = {
        key: _numeric_median([
            (row.get("performance") or {}).get(key) for row in rows
        ])
        for key in performance_keys
    }

    # Pricing is safe only when every non-null published price agrees.
    pricing: dict[str, float | None] = {}
    for key in pricing_keys:
        values = [
            float(value)
            for row in rows
            if isinstance((value := (row.get("pricing") or {}).get(key)), (int, float))
        ]
        pricing[key] = values[0] if values and len(set(values)) == 1 else None

    evaluation_names = {
        name
        for row in rows
        for name in (row.get("evaluations") or {})
    }
    evaluations = {
        name: _numeric_median([
            (row.get("evaluations") or {}).get(name) for row in rows
        ])
        for name in evaluation_names
    }

    return {
        "kind": kind,
        "row_count": len(rows),
        "configuration_labels": sorted({
            label for row in rows
            if (label := _configuration_label(row)) is not None
        }),
        "performance": performance,
        "pricing": pricing,
        "evaluations": evaluations,
        "source_slugs": [row.get("slug") for row in rows],
    }
