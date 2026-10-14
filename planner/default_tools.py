from . import Planner
from .tools import calculate_tool, openai_web_search, fetch_url, llm, memory_tool
from ..adapters.openai import OpenAIAdapter
from .registry import Registry

def register_default_tools(registry: Registry) -> None:
    registry.register_tool(**calculate_tool.calculator_info)

    adapter = OpenAIAdapter.from_env("gpt-5.4-mini")
    tool = openai_web_search.build_openai_web_search_tool(adapter.client)

    registry.register_tool(
        name=tool.name,
        description=tool.description,
        fn=tool.fn,
        config=tool.config,
        quality_prior=tool.quality_prior,
        cost_estimate=tool.cost_estimate,
        version=tool.version,
        metadata=openai_web_search.metadata
    )

    registry.register_tool(**fetch_url.fetch_url_info)

    tool = llm.make_llm_direct_tool()
    registry.register_tool(
        name=tool.name,
        description=tool.description,
        fn=tool.fn,
        config=tool.config,
        version=tool.version,
        metadata={
            "javascript": {
                "name": "llm.text",
                "arguments": {
                    "prompt": "string",
                    "model_id": "string?",
                    "max_tokens": "integer?",
                    "instructions": "string?",
                },
                "returns": "LLMTextResult",
            },
            "capabilities": {"llm_text": True},
        },
    )

    tool = llm.make_llm_smart_tool()
    registry.register_tool(
        name=tool.name,
        description=tool.description,
        fn=tool.fn,
        config=tool.config,
        version=tool.version,
        metadata={
            "javascript": {
                "name": "llm.smart",
                "arguments": {
                    "prompt": "string",
                    "min_quality": "number?",
                    "max_tokens": "number?",
                },
            }
        },
    )

    registry.register_tool(
        name="retrieve_memory_context",
        description="Retrieve relevant conversational memory.",
        fn=memory_tool.retrieve_memory_context,  # ToolInvocation -> ToolResult
        config={
            "defaults": {"max_items": 12},
            "options": {"strategy": ["recent", "semantic", "hybrid"]},
        },
        quality_prior=0.7,
        cost_estimate=0.0,
        metadata={
            "context_enrichment": {
                "phase": "pre_selection",
                "required": True,       # preserve current “always retrieve” behavior
                "failure_is_fatal": False,
                "max_output_chars": 12_000,
            },
        },
    )
