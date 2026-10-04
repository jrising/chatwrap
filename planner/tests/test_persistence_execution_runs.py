import pytest

from planner.persistence import InMemoryRepository
from planner.types import ExecutionRun


def make_run(
    *,
    run_id="run-1",
    response_id="response-1",
    parent_run_id=None,
) -> ExecutionRun:
    return ExecutionRun(
        id=run_id,
        response_id=response_id,
        parent_run_id=parent_run_id,
        source="async function main(input) { return input; }",
        started_at=1000.0,
        input={"query": "test"},
        limits={"max_operations": 10, "max_depth": 3},
        validation_passed=True,
        metadata={"model_id": "planning-model"},
    )


def test_execution_run_round_trip():
    repository = InMemoryRepository()
    run = make_run()

    repository.save_execution_run(run)

    loaded = repository.get_execution_run("run-1")
    assert loaded == run


def test_missing_execution_run_returns_none():
    repository = InMemoryRepository()

    assert repository.get_execution_run("missing") is None
    assert repository.execution_runs_for_response("missing-response") == []


def test_execution_run_can_be_updated_by_resaving_same_id():
    repository = InMemoryRepository()
    run = make_run()

    repository.save_execution_run(run)

    run.status = "completed"
    run.completed_at = 1002.5
    run.result = {"items": ["a", "b"]}
    repository.save_execution_run(run)

    loaded = repository.get_execution_run(run.id)
    assert loaded is not None
    assert loaded.status == "completed"
    assert loaded.completed_at == 1002.5
    assert loaded.result == {"items": ["a", "b"]}

    # Same ID must not produce duplicate index entries.
    assert repository.execution_runs_for_response(run.response_id) == [loaded]


def test_execution_runs_are_deep_copied_on_save_and_read():
    repository = InMemoryRepository()
    run = make_run()

    repository.save_execution_run(run)

    # Mutating caller-owned input after save cannot mutate persistence.
    run.input["query"] = "mutated"
    run.metadata["model_id"] = "other-model"

    loaded = repository.get_execution_run(run.id)
    assert loaded is not None
    assert loaded.input == {"query": "test"}
    assert loaded.metadata == {"model_id": "planning-model"}

    # Mutating a loaded value cannot mutate persistence.
    loaded.limits["max_operations"] = 999
    loaded_again = repository.get_execution_run(run.id)

    assert loaded_again is not None
    assert loaded_again.limits["max_operations"] == 10


def test_execution_runs_are_grouped_by_response_in_save_order():
    repository = InMemoryRepository()

    root = make_run(run_id="root", response_id="response-a")
    child = make_run(
        run_id="child",
        response_id="response-a",
        parent_run_id="root",
    )
    unrelated = make_run(run_id="other", response_id="response-b")

    repository.save_execution_run(root)
    repository.save_execution_run(child)
    repository.save_execution_run(unrelated)

    runs = repository.execution_runs_for_response("response-a")

    assert [run.id for run in runs] == ["root", "child"]
    assert runs[1].parent_run_id == "root"


@pytest.mark.parametrize(
    "run",
    [
        ExecutionRun(
            id="",
            response_id="response-1",
            parent_run_id=None,
            source="async function main(input) {}",
            started_at=1.0,
        ),
        ExecutionRun(
            id="run-1",
            response_id="",
            parent_run_id=None,
            source="async function main(input) {}",
            started_at=1.0,
        ),
    ],
)

def test_execution_run_requires_ids(run):
    repository = InMemoryRepository()

    with pytest.raises(ValueError):
        repository.save_execution_run(run)
