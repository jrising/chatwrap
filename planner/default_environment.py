from .planner import Planner

from .default_plans import register_default_response_plans
from .default_tools import register_default_tools

from .persistence import InMemoryRepository
from .registry import Registry
from ..adapters.openai import OpenAIAdapter

class PlannerEnvironment:
    def __init__(self) -> None:
        self.repository = InMemoryRepository()
        self.registry = Registry()

    def register_defaults(self) -> None:
        self.registry.register_model(
            OpenAIAdapter.from_env("gpt-5.5"),
            model_id="gpt-5.5",
            cost_per_million_tokens=2.0,
            quality_prior=0.85,
            metadata={
                "capabilities": ["javascript_planning"],
                "estimated_latency_s": 3.0,
            },
        )

        register_default_tools(self.registry)
        register_default_response_plans(self.registry)

    def planner(self, conversation_id: str) -> Planner:
        return Planner(
            conversation_id,
            registry=self.registry,
            repository=self.repository,
        )
