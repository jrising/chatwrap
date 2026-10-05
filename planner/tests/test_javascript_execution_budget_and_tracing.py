import time
from unittest.mock import MagicMock, patch

import pytest

from planner.javascript.runtime import (
    ExecutionBudget,
    JavaScriptExecutionContext,
    JavaScriptExecutionError,
    RegistryToolExecutor,
)
from planner.persistence import InMemoryRepository
from planner.registry import Registry
from planner.types import (
    PlannerContext,
    Provenance,
    SourceExcerpt,
    ToolResult,
)


class MockArtifact:
    def __init__(self, artifact_id: str):
        self.id = artifact_id
        self.kind = 'MockArtifact'


def register_js_tool(
    registry: Registry,
    *,
    name: str,
    js_name: str,
    fn,
    cost_estimate: float = 0.01,
) -> None:
    registry.register_tool(
        name=name,
        description=f"Test tool {name}.",
        fn=fn,
        config={},
        cost_estimate=cost_estimate,
        metadata={
            "javascript": {
                "name": js_name,
                "arguments": {},
                "returns": "json",
            },
        },
    )


@pytest.fixture
def repository():
    return InMemoryRepository()


@pytest.fixture
def registry():
    return Registry()


@pytest.fixture
def executor(registry):
    return RegistryToolExecutor(registry)


@pytest.fixture
def execution():
    return JavaScriptExecutionContext(
        run_id="run-1",
        response_id="response-1",
        conversation_id="conversation-1",
        planner_context=PlannerContext(
            user_id_for_memory="user-1",
            current_timestamp=1.0,
            conversation_id="conversation-1",
        ),
    )


@pytest.fixture(autouse=True)
def frozen_time():
    with (
        patch(
            "planner.javascript.runtime.time.time",
            return_value=1_700_000_000.0,
        ),
        patch(
            "planner.javascript.runtime.time.monotonic",
            return_value=1_000.0,
        ),
    ):
        yield


def budget(
    *,
    operations: int = 5,
    tool_cost: float | None = 10.0,
) -> ExecutionBudget:
    return ExecutionBudget(
        deadline_monotonic=time.monotonic() + 60,
        remaining_operations=operations,
        remaining_tool_cost_usd=tool_cost,
    )


def test_operation_budget_rejects_second_tool_call(
    registry,
    repository,
    executor,
    execution,
):
    tool_fn = MagicMock(return_value=ToolResult())
    register_js_tool(
        registry,
        name="test_tool",
        js_name="test.tool",
        fn=tool_fn,
    )

    call_budget = budget(operations=1)

    executor.execute(
        js_name="test.tool",
        arguments={"x": 1},
        execution=execution,
        call_id="call-1",
        budget=call_budget,
        repository=repository,
    )

    assert call_budget.remaining_operations == 0
    tool_fn.assert_called_once()

    with pytest.raises(
        JavaScriptExecutionError,
        match="Execution operation budget exhausted.",
    ):
        executor.execute(
            js_name="test.tool",
            arguments={"x": 2},
            execution=execution,
            call_id="call-2",
            budget=call_budget,
            repository=repository,
        )

    tool_fn.assert_called_once()

    traces = repository.tool_call_traces_for_run("run-1")
    assert len(traces) == 1
    assert traces[0].call_id == "call-1"
    assert traces[0].status == "completed"
    assert traces[0].arguments == {"x": 1}


def test_failed_tool_call_is_persisted(
    registry,
    repository,
    executor,
    execution,
):
    def failing_tool(_invocation):
        raise ValueError("Bad input provided.")

    register_js_tool(
        registry,
        name="failing_tool",
        js_name="test.fail",
        fn=failing_tool,
    )

    with pytest.raises(ValueError, match="Bad input provided."):
        executor.execute(
            js_name="test.fail",
            arguments={"data": "invalid"},
            execution=execution,
            call_id="call-1",
            budget=budget(),
            repository=repository,
        )

    traces = repository.tool_call_traces_for_run("run-1")
    assert len(traces) == 1

    trace = traces[0]
    assert trace.status == "failed"
    assert trace.completed_at == 1_700_000_000.0
    assert trace.error == "ValueError: Bad input provided."
    assert trace.run_id == "run-1"
    assert trace.call_id == "call-1"
    assert trace.js_tool_name == "test.fail"
    assert trace.tool_name == "failing_tool"
    assert trace.tool_version == "1"
    assert trace.arguments == {"data": "invalid"}
    assert trace.started_at == 1_700_000_000.0


def test_completed_trace_contains_pinned_tool_arguments_and_summary(
    registry,
    repository,
    executor,
    execution,
):
    result = ToolResult(
        artifacts=[MockArtifact("art-123"), MockArtifact("art-456")],
        source_excerpts=[
            SourceExcerpt(
                id="excerpt-1",
                text="First test excerpt.",
                provenance=Provenance(
                    source_kind="tool",
                    source_id="test-source",
                    trust_level="external",
                ),
                title="Test source 1",
                locator="https://example.test/1",
            ),
            SourceExcerpt(
                id="excerpt-2",
                text="Second test excerpt.",
                provenance=Provenance(
                    source_kind="tool",
                    source_id="test-source",
                    trust_level="external",
                ),
                title="Test source 2",
                locator="https://example.test/2",
            ),
        ],
        metadata={"source": "test", "lines": 100},
    )
    tool_fn = MagicMock(return_value=result)

    register_js_tool(
        registry,
        name="completed_tool",
        js_name="test.complete",
        fn=tool_fn,
        cost_estimate=0.05,
    )

    executor.execute(
        js_name="test.complete",
        arguments={"param_a": "value_a", "param_b": 123},
        execution=execution,
        call_id="call-abc",
        budget=budget(),
        repository=repository,
    )

    tool_fn.assert_called_once()

    traces = repository.tool_call_traces_for_run("run-1")
    assert len(traces) == 1
    trace = traces[0]

    assert trace.run_id == "run-1"
    assert trace.call_id == "call-abc"
    assert trace.js_tool_name == "test.complete"
    assert trace.tool_name == "completed_tool"
    assert trace.tool_version == "1"
    assert trace.arguments == {"param_a": "value_a", "param_b": 123}
    assert trace.status == "completed"
    assert trace.started_at == 1_700_000_000.0
    assert trace.completed_at == 1_700_000_000.0
    assert trace.result_summary == {
        "artifact_ids": ["art-123", "art-456"],
        "source_excerpt_count": 2,
        "metadata": {"source": "test", "lines": 100},
    }


def test_tool_cost_budget_rejects_call_before_execution(
    registry,
    repository,
    executor,
    execution,
):
    tool_fn = MagicMock(return_value=ToolResult())
    register_js_tool(
        registry,
        name="expensive_tool",
        js_name="test.expensive",
        fn=tool_fn,
        cost_estimate=0.10,
    )

    call_budget = budget(operations=5, tool_cost=0.05)

    with pytest.raises(
        JavaScriptExecutionError,
        match="Execution tool-cost budget exhausted.",
    ):
        executor.execute(
            js_name="test.expensive",
            arguments={"amount": 100},
            execution=execution,
            call_id="call-costly",
            budget=call_budget,
            repository=repository,
        )

    tool_fn.assert_not_called()
    assert repository.tool_call_traces_for_run("run-1") == []
    assert call_budget.remaining_operations == 5
    assert call_budget.remaining_tool_cost_usd == 0.05
