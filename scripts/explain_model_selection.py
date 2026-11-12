#!/usr/bin/env python3
"""
Explain model selection for a sample conversation.

- loads the catalog/inventory
- wires OpenAI, Gemini, and xAI adapter factories
- accepts `--prompt` or `--conversation`
- calls `selector.explain(...)`
- prints selected model and score components

Usage:
  python scripts/explain_model_selection.py \
    --prompt "What are the latest US climate policy developments?" \
    --purpose javascript_planning

  python scripts/explain_model_selection.py \
    --conversation conversation.json \
    --max-tokens 1200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..adapters.openai import OpenAIAdapter
from ..adapters.gemini import GoogleAdapter

from ..modelselect.catalog import ModelsDevCatalog
from ..modelselect.inventory import ModelsDevInventory
from ..modelselect.selector import ModelSelector
from ..modelselect.artificial_analysis import ArtificialAnalysisCatalog

# Use your actual repository implementation here.
from ..planner.persistence import InMemoryRepository

def openai_factory(model_id: str, row: dict[str, Any]):
    # models.dev ids are usually provider/model-name.
    provider_model = model_id.split("/", 1)[1] if "/" in model_id else model_id
    return OpenAIAdapter.from_env(provider_model)


def gemini_factory(model_id: str, row: dict[str, Any]):
    provider_model = model_id.split("/", 1)[1] if "/" in model_id else model_id
    return GoogleAdapter.from_env(provider_model)


def load_messages(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.conversation:
        data = json.loads(Path(args.conversation).read_text())
        if isinstance(data, dict) and "messages" in data:
            data = data["messages"]
        if not isinstance(data, list):
            raise ValueError("Conversation JSON must be a list or {'messages': [...]}.")

        return [dict(message) for message in data]

    return [{"role": "user", "content": args.prompt}]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="Explain whether current AI models can reliably use tools.")
    parser.add_argument("--conversation")
    parser.add_argument("--purpose", default="default")
    parser.add_argument("--max-tokens", type=int, default=800)
    parser.add_argument("--min-quality", type=float)
    parser.add_argument("--max-cost-usd", type=float, default=0.1)
    parser.add_argument("--max-latency-s", type=float)
    parser.add_argument(
        "--required-capability",
        action="append",
        default=['text_output'],
        help="May be repeated, e.g. --required-capability javascript_planning",
    )
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument(
        "--cache",
        default=".cache/models.dev/models.json",
        help="Path for models.dev cache.",
    )
    parser.add_argument("--top", type=int, default=200)
    args = parser.parse_args()

    messages = load_messages(args)

    analysis_catalog = ArtificialAnalysisCatalog(
        cache_path=".cache/artificial_analysis/language_models.json"
    )

    catalog = ModelsDevCatalog(cache_path=args.cache)
    inventory = ModelsDevInventory(
        catalog=catalog,
        analysis_catalog=analysis_catalog,
        adapter_factories={
            # Adjust keys to match the provider prefixes in models.dev.
            "openai": openai_factory,
            "google": gemini_factory,
            "gemini": gemini_factory,
            # "x-ai": xai_factory,
            # "xai": xai_factory,
        },
    )
    inventory.refresh(force=args.force_refresh)

    repository = InMemoryRepository()
    selector = ModelSelector(
        inventory=inventory,
        evidence_store=repository,
    )

    explanation = selector.explain(
        messages=messages,
        max_tokens=args.max_tokens,
        purpose=args.purpose,
        min_quality=args.min_quality,
        max_cost_usd=args.max_cost_usd,
        max_latency_s=args.max_latency_s,
        required_capabilities=args.required_capability,
    )

    print("\nSelected model")
    print("==============")
    print(f"{explanation.selected.model_id}@{explanation.selected.version}")
    print()

    print("Top candidates")
    print("==============")
    for row in explanation.candidates[: args.top]:
        status = "OK" if row.allowed else f"REJECTED: {row.rejection_reason}"
        print(f"\n{row.model_id}@{row.version}  [{status}]")
        print(f"  score: {row.score:.4f}" if row.score is not None else "  score: n/a")
        for name, value in row.components.items():
            print(f"  {name}: {value}")

    if explanation.rejections:
        print("\nRejected count")
        print("==============")
        print(len(explanation.rejections))


if __name__ == "__main__":
    main()
