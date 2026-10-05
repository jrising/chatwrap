from __future__ import annotations

import time

from chatwrap.planner.persistence import InMemoryRepository
from chatwrap.planner.planner2 import Planner
from chatwrap.planner.registry import Registry
from chatwrap.planner.types import PlanSpec


class FakeModelAdapter:
    adapter_id = "fake-planning-model"

    def __init__(self) -> None:
        self.messages_seen = []

    def allowed(self, tokens: int) -> bool:
        return True

    def chat_response(self, messages, max_tokens=None) -> str:
        self.messages_seen.append(messages)
        return (
            "Visible answer.\n"
            "```plan\n"
            "async function main(input) {\n"
            "  return { ok: true, response_id: input.response_id };\n"
            "}\n"
            "```"
        )

    def stream_response(self, messages, max_tokens=None):
        yield self.chat_response(messages, max_tokens=max_tokens)


class FakeJavaScriptRuntime:
    """Avoids requiring Deno in this Planner/Responder integration test."""

    def __init__(self, repository) -> None:
        self.repository = repository
        self.calls = []

    def execute(self, plan, input, *, execution):
        self.calls.append((plan, input, execution))

        run = self.repository.get_execution_run(execution.run_id)
        assert run is not None

        run.status = "completed"
        run.completed_at = time.time()
        run.result = {"ok": True, "response_id": input["response_id"]}
        self.repository.save_execution_run(run)

        return run.result


def test_javascript_planning_response_persists_visible_answer_run_and_result():
    repository = InMemoryRepository()
    registry = Registry()
    adapter = FakeModelAdapter()

    registry.register_model(
        adapter,
        model_id="fake-planning-model",
        cost_per_million_tokens=1.0,
    )
    registry.register_plan(
        PlanSpec(
            plan_id="javascript-planning",
            version="1",
            model_id="fake-planning-model",
            template_id="javascript_planning",
            metadata={"execution_mode": "javascript_planning"},
        )
    )

    planner = Planner(
        conversation_id="conversation-1",
        repository=repository,
        registry=registry,
    )

    # Planner._responder_for() should pass this runtime to
    # JavaScriptPlanningResponder.
    fake_runtime = FakeJavaScriptRuntime(repository)
    planner.javascript_runtime = fake_runtime

    response = planner.chat_response([
        {"role": "user", "content": "Please investigate this."},
    ])

    assert response.text == "Visible answer."
    assert response.model == "fake-planning-model"

    record = repository.get_response_record(response.id)
    assert record is not None
    assert record.status == "completed"
    assert record.visible_text == "Visible answer."
    assert len(record.execution_run_ids) == 1
    assert len(record.artifact_ids) == 1

    run_id = record.execution_run_ids[0]
    run = repository.get_execution_run(run_id)
    assert run is not None
    assert run.status == "completed"
    assert run.depth == 0
    assert run.parent_run_id is None
    assert run.validation_passed is True
    assert "async function main(input)" in run.plan_source
    assert run.result == {"ok": True, "response_id": response.id}

    artifacts = repository.get_artifacts(
        "conversation-1",
        artifact_ids=record.artifact_ids,
        status=None,
    )
    assert len(artifacts) == 1
    assert artifacts[0].kind == "javascript_plan_result"
    assert artifacts[0].content == {
        "run_id": run_id,
        "status": "completed",
        "result": {"ok": True, "response_id": response.id},
    }

    assert len(fake_runtime.calls) == 1
    executed_plan, execution_input, execution_context = fake_runtime.calls[0]
    assert execution_input["response_id"] == response.id
    assert execution_context.run_id == run_id
    assert "async function main(input)" in executed_plan.source

    # Confirms the model received the JS planning instruction.
    assert any(
        "optional execution plan" in str(message.get("content", ""))
        for message in adapter.messages_seen[0]
    )
