import time

from .planner import PlannerEnvironment, PlannerContext, ToolBinding
from .planner.types import ToolInvocation
from .adapters.openai import OpenAIAdapter

environment = PlannerEnvironment()
environment.register_defaults()

planner = environment.planner("example")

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
    max_tokens=800,
    context=context,
)

print(planner.current_plan_text())

for chunk in response:
    print(chunk, end="", flush=True)

print(planner.explain(response.id))
