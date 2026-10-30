from .types import PlanSpec, ToolBinding
from .registry import Registry

def register_default_response_plans(registry: Registry) -> None:
    plans = (
        PlanSpec(
            plan_id="web_rag",
            version="2",
            model_id=None,
            template_id="web_rag",
            tool_bindings=(ToolBinding("openai_web_search", "1"),),
            quality_prior=0.78,
            metadata={
                "execution_mode": "web_rag_js",
                "estimated_cost_usd": 0.03,
                "estimated_latency_s": 9.0,
                "model_request": {
                    "min_quality": 0.82,
                    "selection_profile": "quality_first",
                    "quality_weight": 4.0,
                    "cost_weight": 0.35,
                    "latency_weight": 0.03,
                    "benchmark_prior_weight": 20.0,
                    "required_capabilities": ["javascript_planning"],
                },
            },
        ),
        PlanSpec(
            plan_id="parallel_direct_web",
            version="1",
            model_id=None,
            template_id="parallel_direct_web",
            tool_bindings=(ToolBinding("openai_web_search", "1"),),
            quality_prior=0.74,
            metadata={
                "execution_mode": "parallel_direct_web_js",
                "model_request": {
                    "min_quality": 0.82,
                    "selection_profile": "quality_first",
                    "quality_weight": 4.0,
                    "cost_weight": 0.35,
                    "latency_weight": 0.03,
                    "benchmark_prior_weight": 20.0,
                    "required_capabilities": ["javascript_planning"],
                    "purpose": "parallel_direct_web",
                },
                "estimated_cost_usd": 0.030,
                "estimated_latency_s": 4.0,
            },
        ),
        PlanSpec(
            plan_id="javascript_planning",
            version="1",
            model_id=None,
            template_id="javascript_planning",
            metadata={
                "execution_mode": "javascript_planning",
                "model_request": {
                    "min_quality": 0.82,
                    "selection_profile": "quality_first",
                    "quality_weight": 4.0,
                    "cost_weight": 0.35,
                    "latency_weight": 0.03,
                    "benchmark_prior_weight": 20.0,
                    "required_capabilities": ["javascript_planning"],
                    "purpose": "javascript_planning",
                },
            }
        ),
    )
    for plan in plans:
        registry.register_plan(plan)
