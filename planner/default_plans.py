from .types import PlanSpec, ToolBinding

def register_default_response_plans(planner_cls, *, model_id: str) -> None:
    plans = (
        PlanSpec(
            plan_id="direct_with_plan",
            version="1",
            model_id=model_id,
            template_id="direct_with_plan",
            quality_prior=0.60,
            metadata={
                "execution_mode": "direct",
                "estimated_cost_usd": 0.004,
                "estimated_latency_s": 2.0,
            },
        ),
        PlanSpec(
            plan_id="web_rag",
            version="1",
            model_id=model_id,
            template_id="web_rag",
            tool_bindings=(ToolBinding("openai_web_search", "1"),),
            quality_prior=0.78,
            metadata={
                "execution_mode": "rag",
                "estimated_cost_usd": 0.025,
                "estimated_latency_s": 7.0,
            },
        ),
        PlanSpec(
            plan_id="parallel_direct_web",
            version="1",
            model_id=model_id,
            template_id="parallel_direct_web",
            tool_bindings=(ToolBinding("openai_web_search", "1"),),
            quality_prior=0.74,
            metadata={
                "execution_mode": "parallel",
                "estimated_cost_usd": 0.030,
                "estimated_latency_s": 4.0,
            },
        ),
    )
    for plan in plans:
        planner_cls.register_plan(plan)
