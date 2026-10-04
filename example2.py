import time

from .planner.tools import openai_web_search
from .adapters.openai import OpenAIAdapter  # Adjust class name/constructor if needed.
from .planner import Planner, PlanSpec, PlannerContext, ToolBinding
from .planner.types import ToolInvocation
from .planner.default_plans import register_default_response_plans

adapter = OpenAIAdapter.from_env("gpt-5.4-mini")

tool = openai_web_search.build_openai_web_search_tool(adapter.client)

Planner.register_tool(
    name=tool.name,
    description=tool.description,
    fn=tool.fn,
    config=tool.config,
    quality_prior=tool.quality_prior,
    cost_estimate=tool.cost_estimate,
    version=tool.version,
)


Planner.register_model(
    adapter,
    model_id="gpt-5.4-mini",
    cost_per_million_tokens=2.0,
    quality_prior=0.85,
)

register_default_response_plans(Planner, model_id="gpt-5.4-mini")

planner = Planner(conversation_id="example")

context = PlannerContext(
    user_id_for_memory="user",
    current_timestamp=time.time(),
)

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant that explains things clearly.",
    },
    {
        "role": "user",
        "content": (
            "I heard that the Andromeda galaxy is headed toward us. "
            "How soon might it collide with our galaxy?"
        ),
    },
]

response = planner.stream_response(
    messages,
    max_tokens=200,
    context=context,
)

print(planner.current_plan_text())

for chunk in response:
    print(chunk, end="", flush=True)

print(planner.explain(response.id))
