import time
from .planner.tools import calculate_tool
from .planner.Planner import Planner, PlannerContext

Planner.register_tool(**calculate_tool.calculator_info)
planner_context = PlannerContext(user_id_for_memory="user", current_timestamp=time.time())
planner = Planner(conversation_id="example")

messages = [{"role": "system", "content": "You are a helpful assistant that explains things clearly."},
            {"role": "user", "content": "I heard that the Andromeda galaxy is headed toward us. How soon might it collide with our galaxy?"}]

response_stream = planner.stream_response(
    messages,
    max_tokens=200,
    context=planner_context)

for token in response_stream:
    print(token, end="")


