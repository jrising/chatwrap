import re

import pytest

from chatwrap.adapters import openai
from chatwrap.planner.javascript.api import javascript_prompt
from chatwrap.planner.javascript.runtime import JavaScriptRuntime, extract_plan
from chatwrap.planner.registry import Registry

## Run from arachne dir:
## python -m pytest -v chatwrap/planner/tests/integration/test_javascript_planning.py

@pytest.fixture
def live_adapter():
    # Use the same configured adapter the application already uses.
    return openai.OpenAIAdapter.from_env("gpt-5.4-mini")

@pytest.mark.integration
def test_live_model_authors_parseable_calculation_plan(live_adapter):
    registry = Registry()
    prompt = javascript_prompt(registry)

    print(prompt)
    
    text = live_adapter.chat_response(
        [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": """Reply with one short visible sentence, then exactly
one ```plan block. The plan must define main(input), calculate 2 + 3 * 7 in
JavaScript, and return JSON with {"answer": 23}. Do not use tools.""",
            },
        ],
        max_tokens=400,
    )

    print(text)
    visible, plan = extract_plan(text)

    assert visible.strip()
    assert plan is not None
    assert re.search(r"2\s*\+\s*3\s*\*\s*7", plan.source)


@pytest.mark.integration
def test_live_model_calculation_plan_executes(live_adapter):
    registry = Registry()
    text = live_adapter.chat_response(
        [
            {"role": "system", "content": javascript_prompt(registry)},
            {
                "role": "user",
                "content": """Return a short visible answer and exactly one plan.
Its main(input) must return {"answer": 23}, calculated as 2 + 3 * 7.""",
            },
        ],
        max_tokens=400,
    )

    _, plan = extract_plan(text)
    assert plan is not None

    runtime = JavaScriptRuntime(
        registry,
        tool_executor=lambda *_args, **_kwargs: None,
    )
    result = runtime.execute(plan, input={})
    assert result == {"answer": 23}
