from .planner import Planner

from .default_plans import register_default_response_plans
from .default_tools import register_default_tools

from .persistence import InMemoryRepository
from .registry import Registry

from ..modelselect.catalog import ModelsDevCatalog
from ..modelselect.inventory import ModelsDevInventory
from ..modelselect.selector import ModelSelector
from ..modelselect.artificial_analysis import ArtificialAnalysisCatalog
from ..adapters.openai import OpenAIAdapter
from ..adapters.gemini import GoogleAdapter

def openai_factory(model_id, row):
    return OpenAIAdapter.from_env(model_id.split("/", 1)[-1])

def gemini_factory(model_id, row):
    return GoogleAdapter.from_env(model_id.split("/", 1)[-1])


class PlannerEnvironment:
    def __init__(self) -> None:
        self.repository = InMemoryRepository()
        self.registry = Registry()
        self.model_selector = None
        
    def register_defaults(self) -> None:
        analysis_catalog = ArtificialAnalysisCatalog(
            cache_path=".cache/artificial_analysis/language_models.json"
        )
        catalog = ModelsDevCatalog(cache_path=".cache/models.dev/models.json")
        inventory = ModelsDevInventory(
            catalog=catalog,
            analysis_catalog=analysis_catalog,
            adapter_factories={
                "openai": openai_factory,
                "google": gemini_factory,
                "gemini": gemini_factory,
            },
        )
        inventory.refresh()

        self.model_selector = ModelSelector(
            inventory=inventory,
            evidence_store=self.repository,
        )

        register_default_tools(self.registry)
        register_default_response_plans(self.registry)

    def planner(self, conversation_id: str) -> Planner:
        if self.model_selector is None:
            raise RuntimeError("Call register_defaults() first.")
        return Planner(
            conversation_id,
            registry=self.registry,
            repository=self.repository,
            model_selector=self.model_selector
        )
