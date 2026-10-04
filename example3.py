import time

from .planner.tools import openai_web_search, fetch_url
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

Planner.register_tool(**fetch_url.fetch_url_info)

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

query = """What should I know about each of the people on this department visit list?

9:30    Breakfast (at Kimpton St. George lobby (pickup))
Organizer: Jeffrey Sun.    
10:30    Jacquelyn Pless, Rotman School of Management
Meeting in Rotman 7032 (South Building)    
11:00    Christian Spielmann, Max Gluskin House, 150 St. George Street, room 350    
11:30    Karen Clay, Max Gluskin House, 150 St. George Street, room 323    
12:00    Lunch (at Gallery Grill, Meet at GE166)
Organizer: Larasati Wulandari. Other participant: Benjamin Lauzon
"""

messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant that explains things clearly.",
    },
    {
        "role": "user",
        "content": query,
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
