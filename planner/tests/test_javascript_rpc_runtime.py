import sys
import textwrap

from planner.javascript.runtime import (
    JavaScriptExecutionContext,
    JavaScriptRuntime,
)
from planner.persistence import InMemoryRepository
from planner.registry import Registry
from planner.types import (
    ExecutionRun,
    JavaScriptPlan,
    PlannerContext,
    ToolResult,
)


def test_rpc_tool_call_executes_registered_tool_and_completes_run(tmp_path):
    # A deterministic stand-in for worker.js/Deno. It speaks the same
    # line-delimited JSON-RPC protocol but needs no Deno installation.
    worker = tmp_path / "fake_worker.py"
    worker.write_text(textwrap.dedent("""
        import json
        import sys

        start = json.loads(sys.stdin.readline())
        assert start["method"] == "execution.start"

        print(json.dumps({
            "jsonrpc": "2.0",
            "id": "call-1",
            "method": "tool.call",
            "params": {
                "name": "math.double",
                "arguments": {"value": 21},
            },
        }), flush=True)

        result = json.loads(sys.stdin.readline())
        assert result["id"] == "call-1"
        assert result["result"]["metadata"]["doubled"] == 42

        print(json.dumps({
            "jsonrpc": "2.0",
            "method": "execution.completed",
            "params": {
                "result": {
                    "answer": result["result"]["metadata"]["doubled"],
                },
            },
        }), flush=True)
    """))

    registry = Registry()
    seen_invocations = []

    def double_tool(invocation):
        seen_invocations.append(invocation)
        return ToolResult(metadata={"doubled": invocation.arguments["value"] * 2})

    registry.register_tool(
        name="double",
        description="Double an integer.",
        fn=double_tool,
        config={},
        metadata={
            "javascript": {
                "name": "math.double",
                "arguments": {"value": "integer"},
                "returns": "json",
            },
        },
    )

    repository = InMemoryRepository()
    run = ExecutionRun(
        id="run-1",
        response_id="response-1",
        parent_run_id=None,
        source="async function main(input) { return input; }",
        started_at=1.0,
        validation_passed=True,
    )
    repository.save_execution_run(run)

    runtime = JavaScriptRuntime(
        registry,
        repository,
        worker_command=(sys.executable, str(worker)),
    )
    execution = JavaScriptExecutionContext(
        run_id="run-1",
        response_id="response-1",
        conversation_id="conversation-1",
        planner_context=PlannerContext(
            user_id_for_memory="user-1",
            current_timestamp=1.0,
            conversation_id="conversation-1",
        ),
    )

    result = runtime.execute(
        JavaScriptPlan(
            source="async function main(input) { return input; }",
            max_wall_time_s=5,
        ),
        {"request": "test"},
        execution=execution,
    )

    assert result == {"answer": 42}

    assert len(seen_invocations) == 1
    invocation = seen_invocations[0]
    assert invocation.operation_id == "run-1:tool:call-1"
    assert invocation.conversation_id == "conversation-1"
    assert invocation.arguments == {"value": 21}
    assert invocation.provenance_requirements["execution_run_id"] == "run-1"
    assert invocation.provenance_requirements["response_id"] == "response-1"

    saved = repository.get_execution_run("run-1")
    assert saved is not None
    assert saved.status == "completed"
    assert saved.result == {"answer": 42}
    assert saved.completed_at is not None
