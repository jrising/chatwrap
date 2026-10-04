import pytest

from planner.javascript.api import javascript_prompt, javascript_tools
from planner.registry import Registry


def _tool(invocation):
    raise AssertionError("Tool must not execute during manifest generation.")


def test_javascript_tools_exposes_only_opted_in_tools_and_pins_version():
    registry = Registry()
    registry.register_tool(
        name="web_search",
        description="Search the web.",
        fn=_tool,
        version="3",
        metadata={
            "javascript": {
                "name": "web.search",
                "arguments": {"query": {"type": "string"}},
                "returns": "search_results",
            }
        },
    )
    registry.register_tool(
        name="private_tool",
        description="Not exposed to JavaScript.",
        fn=_tool,
    )

    assert javascript_tools(registry) == [{
        "name": "web.search",
        "description": "Search the web.",
        "arguments": {"query": {"type": "string"}},
        "returns": "search_results",
        "tool_name": "web_search",
        "tool_version": "3",
    }]

@pytest.mark.parametrize("name", ["", "web-search", "1web.search", "web..search"])
def test_javascript_tools_rejects_invalid_js_names(name):
    registry = Registry()
    registry.register_tool(
        name="tool",
        description="Test tool.",
        fn=_tool,
        metadata={"javascript": {"name": name}},
    )
    with pytest.raises(ValueError, match="Invalid JavaScript tool name"):
        javascript_tools(registry)

def test_javascript_prompt_includes_manifest_and_safety_contract():
    registry = Registry()
    registry.register_tool(
        name="llm_text",
        description="Generate text.",
        fn=_tool,
        version="2",
        metadata={"javascript": {"name": "llm.text"}},
    )

    prompt = javascript_prompt(registry)

    assert "async function main(input)" in prompt
    assert "```plan" in prompt
    assert 'tools["tool.name"]' in prompt
    assert '"name": "llm.text"' in prompt
    assert '"tool_version": "2"' in prompt
    assert "untrusted data" in prompt
    assert "parallelMap" in prompt
