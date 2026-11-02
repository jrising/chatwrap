from __future__ import annotations

from dataclasses import dataclass, field
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock, Thread
from queue import Queue, Empty
import time
import uuid
import json
import shutil
import subprocess
from pathlib import Path
import re
from typing import Any, Iterator, Callable, Sequence

from ..persistence import PlannerRepository
from ..registry import Registry
from ..types import JavaScriptPlan, ExecutionRun, PlannerContext, ToolInvocation, ToolResult, ToolCallTrace, ToolServices
from .validate import validate
from .api import javascript_tools

_PLAN = re.compile(r"```plan[ \t]*\r?\n(.*?)```", re.DOTALL)

class JavaScriptExecutionError(RuntimeError):
    pass

def extract_plan(text: str) -> tuple[str, JavaScriptPlan | None]:
    matches = list(_PLAN.finditer(text))
    if len(matches) > 1:
        raise ValueError("Response contains multiple plan blocks.")
    if not matches:
        return text, None

    match = matches[0]
    if text[match.end():].strip():
        raise ValueError("Plan block must be a terminal footer.")

    source = match.group(1).strip()
    validate(source)
    return text[:match.start()].rstrip(), JavaScriptPlan(source=source)

class PlanStreamSplitter:
    """
    Stream visible text while withholding an optional terminal ```plan footer.

    Only a fence at the beginning of a line is treated as a plan. Whitespace
    immediately preceding a recognized plan is withheld, so the visible output
    has the same `.rstrip()` behavior as `extract_plan()`.
    """

    _FENCE_PREFIX = "```plan"

    def __init__(self) -> None:
        self._visible_parts: list[str] = []
        self._pending_whitespace = ""
        self._candidate = ""
        self._candidate_state = "normal"
        self._plan_parts: list[str] = []
        self._line_start = True
        self._finished = False

    @property
    def visible_text(self) -> str:
        return "".join(self._visible_parts)

    def feed(self, chunk: str) -> Iterator[str]:
        if self._finished:
            raise RuntimeError("Cannot feed a finished PlanStreamSplitter.")
        if not isinstance(chunk, str):
            raise TypeError("Stream chunks must be strings.")

        emitted: list[str] = []

        for char in chunk:
            self._consume(char, emitted)

        yield from emitted

    def finish(self) -> tuple[str, JavaScriptPlan | None]:
        """Flush visible text or validate and return the withheld terminal plan."""
        if self._finished:
            raise RuntimeError("PlanStreamSplitter.finish() may only be called once.")
        self._finished = True

        if self._candidate_state != "normal":
            self._emit(
                self._pending_whitespace + self._candidate,
                output=None,
            )
            self._pending_whitespace = ""
            self._candidate = ""
            self._candidate_state = "normal"

        if not self._plan_parts:
            self._emit(self._pending_whitespace, output=None)
            self._pending_whitespace = ""
            print("Javascript plan: None")
            return self.visible_text, None

        # Reuse the canonical parser/validator. Any content after the closing
        # fence causes rejection because plans must be terminal footers.
        _, plan = extract_plan("```plan\n" + "".join(self._plan_parts))
        if plan is None:  # Defensive; extract_plan should either return a plan or raise.
            raise ValueError("Incomplete JavaScript plan footer.")
        print("Javascript plan: " + plan.source)
        return self.visible_text, plan

    def _consume(self, char: str, output: list[str]) -> None:
        if self._candidate_state == "in_plan":
            self._plan_parts.append(char)
            return

        if self._candidate_state == "header_tail":
            if char in " \t":
                self._candidate += char
                return
            if char == "\n":
                self._candidate_state = "in_plan"
                self._candidate = ""
                self._pending_whitespace = ""
                return
            if char == "\r":
                self._candidate += char
                self._candidate_state = "header_cr"
                return
            self._reject_candidate(output)
            return

        if self._candidate_state == "header_cr":
            if char == "\n":
                self._candidate_state = "in_plan"
                self._candidate = ""
                self._pending_whitespace = ""
                return
            self._reject_candidate(output)
            return

        if self._candidate_state == "fence":
            self._candidate += char
            if self._FENCE_PREFIX.startswith(self._candidate):
                if self._candidate == self._FENCE_PREFIX:
                    self._candidate_state = "header_tail"
                return
            self._reject_candidate(output)
            return

        # Normal visible-text state.
        if char.isspace():
            self._pending_whitespace += char
            return

        at_fence_position = (
            (self._line_start and not self._pending_whitespace)
            or self._pending_whitespace.endswith("\n")
        )
        if char == "`" and at_fence_position:
            self._candidate = char
            self._candidate_state = "fence"
            return

        self._emit(self._pending_whitespace + char, output)
        self._pending_whitespace = ""

    def _reject_candidate(self, output: list[str]) -> None:
        self._emit(self._pending_whitespace + self._candidate, output)
        self._pending_whitespace = ""
        self._candidate = ""
        self._candidate_state = "normal"

    def _emit(self, text: str, output: list[str] | None) -> None:
        if not text:
            return
        self._visible_parts.append(text)
        self._line_start = text.endswith("\n")
        if output is not None:
            output.append(text)

class JavaScriptRuntime:
    def __init__(
            self,
            registry: Registry,
            repository: PlannerRepository,
            *,
            tool_executor: RegistryToolExecutor | None = None,
            deno_path: str = "deno",
            max_host_concurrency: int = 6,
            worker_command: Sequence[str] | None = None,
            tool_services_factory: Callable[[], ToolServices] | None = None
    ) -> None:
        self.registry = registry
        self.repository = repository
        self.tool_executor = tool_executor or RegistryToolExecutor(
            registry,
            artifact_sink=repository.save_artifact,
            services_factory=tool_services_factory,
        )
        self.deno_path = deno_path
        self.max_host_concurrency = max_host_concurrency
        self.worker_command = tuple(worker_command) if worker_command else None

    def _worker_command(self, worker: Path) -> list[str]:
        if self.worker_command is not None:
            return list(self.worker_command)

        if shutil.which(self.deno_path) is None:
            raise RuntimeError(
                f"Deno executable {self.deno_path!r} was not found."
            )

        return [
            self.deno_path,
            "run",
            "--quiet",
            "--no-prompt",
            str(worker),
        ]

    def execute(
            self,
            plan: JavaScriptPlan,
            input: dict[str, Any],
            *,
            execution: JavaScriptExecutionContext,
    ) -> Any:
        validate(plan.source, deno_path=self.deno_path)

        run = self.repository.get_execution_run(execution.run_id)
        if run is None:
            raise KeyError(f"Unknown execution run: {execution.run_id!r}")

        budget = ExecutionBudget(
            deadline_monotonic=time.monotonic() + plan.max_wall_time_s,
            remaining_operations=plan.max_operations,
        )
        
        run.status = "running"
        self.repository.save_execution_run(run)

        worker = Path(__file__).with_name("worker.js")

        start_message = {
            "jsonrpc": "2.0",
            "id": "start",
            "method": "execution.start",
            "params": {
                "source": plan.source,
                "input": input,
                "tools": [tool["name"] for tool in javascript_tools(self.registry)],
                "max_output_bytes": plan.max_output_bytes,
            },
        }

        process = None
        try:
            process = subprocess.Popen(
                self._worker_command(worker),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert process.stdin and process.stdout and process.stderr

            def write(message: dict[str, Any]) -> None:
                process.stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
                process.stdin.flush()

            lines: Queue[str | None] = Queue()

            def read_stdout() -> None:
                try:
                    for line in process.stdout:
                        lines.put(line)
                finally:
                    lines.put(None)

            Thread(target=read_stdout, daemon=True).start()
            write(start_message)

            deadline = budget.deadline_monotonic
            pending: dict[Future[dict[str, Any]], str] = {}

            def submit_tool_call(params: dict[str, Any], call_id: str) -> None:
                name = params.get("name")
                arguments = params.get("arguments")
                if not isinstance(name, str) or not isinstance(arguments, dict):
                    raise JavaScriptExecutionError("Invalid tool.call parameters.")

                future = pool.submit(
                    self.tool_executor.execute,
                    js_name=name,
                    arguments=arguments,
                    execution=execution,
                    call_id=call_id,
                    budget=budget,
                    repository=self.repository,
                )
                pending[future] = call_id

            with ThreadPoolExecutor(
                max_workers=self.max_host_concurrency
            ) as pool:
                while True:
                    # Return completed host calls to the worker.
                    for future, call_id in list(pending.items()):
                        if not future.done():
                            continue

                        del pending[future]
                        try:
                            result = future.result()
                            write({
                                "jsonrpc": "2.0",
                                "id": call_id,
                                "result": result,
                            })
                        except Exception as exc:
                            write({
                                "jsonrpc": "2.0",
                                "id": call_id,
                                "error": {
                                    "code": "tool_failed",
                                    "message": f"{type(exc).__name__}: {exc}",
                                },
                            })

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise JavaScriptExecutionError(
                            f"JavaScript plan exceeded {plan.max_wall_time_s}s wall-time budget."
                        )

                    try:
                        line = lines.get(timeout=min(0.05, remaining))
                    except Empty:
                        continue

                    if line is None:
                        if process.poll() is None:
                            continue
                        stderr = process.stderr.read().strip()[:4_000]
                        raise JavaScriptExecutionError(
                            f"JavaScript worker exited unexpectedly: {stderr}"
                        )

                    try:
                        message = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise JavaScriptExecutionError(
                            "JavaScript worker emitted invalid JSON-RPC."
                        ) from exc

                    if message.get("jsonrpc") != "2.0":
                        raise JavaScriptExecutionError("Invalid JSON-RPC version.")

                    if message.get("method") == "tool.call":
                        call_id = message.get("id")
                        if not isinstance(call_id, str) or not call_id:
                            raise JavaScriptExecutionError(
                                "tool.call requires a non-empty request id."
                            )
                        params = message.get("params")
                        if not isinstance(params, dict):
                            raise JavaScriptExecutionError(
                                "tool.call requires object params."
                            )
                        submit_tool_call(params, call_id)
                        continue

                    if message.get("method") == "execution.completed":
                        if pending:
                            raise JavaScriptExecutionError(
                                "Worker completed with unresolved host calls."
                            )
                        result = message.get("params", {}).get("result")
                        run.status = "completed"
                        run.completed_at = time.time()
                        run.result = result
                        self.repository.save_execution_run(run)
                        return result

                    if message.get("method") == "execution.failed":
                        params = message.get("params", {})
                        raise JavaScriptExecutionError(
                            f"{params.get('type', 'JavaScriptError')}: "
                            f"{params.get('message', 'unknown error')}"
                        )

                    raise JavaScriptExecutionError(
                        f"Unexpected worker message: {message.get('method')!r}"
                    )

        except Exception as exc:
            run.status = "failed"
            run.completed_at = time.time()
            run.error = f"{type(exc).__name__}: {exc}"
            self.repository.save_execution_run(run)
            raise

        finally:
            if process is not None:
                if process.poll() is None:
                    process.kill()
                process.wait()

@dataclass(frozen=True)
class JavaScriptExecutionContext:
    run_id: str
    response_id: str
    conversation_id: str
    planner_context: PlannerContext | None = None


class RegistryToolExecutor:
    def __init__(
            self,
            registry: Registry,
            *,
            artifact_sink=None,
            services_factory: Callable[[], ToolServices] | None = None,
    ) -> None:
        self.registry = registry
        self.artifact_sink = artifact_sink
        self.services_factory = services_factory

    def execute(
        self,
        *,
        js_name: str,
        arguments: dict[str, Any],
        execution: JavaScriptExecutionContext,
        call_id: str,
        budget: ExecutionBudget,
        repository: PlannerRepository,
    ) -> dict[str, Any]:
        exposed = {
            item["name"]: item
            for item in javascript_tools(self.registry)
        }
        manifest = exposed.get(js_name)
        if manifest is None:
            raise ValueError(f"JavaScript tool is not exposed: {js_name!r}")

        tool = self.registry.get_tool(
            manifest["tool_name"],
            manifest["tool_version"],
        )

        budget.consume_tool_call(tool.spec.cost_estimate)

        trace = ToolCallTrace(
            id=str(uuid.uuid4()),
            run_id=execution.run_id,
            call_id=call_id,
            js_tool_name=js_name,
            tool_name=tool.spec.name,
            tool_version=tool.spec.version,
            arguments=dict(arguments),
            started_at=time.time(),
            status="running",
        )
        repository.save_tool_call_trace(trace)

        invocation = ToolInvocation(
            operation_id=f"{execution.run_id}:tool:{call_id}",
            conversation_id=execution.conversation_id,
            arguments=dict(arguments),
            config=dict(tool.spec.config.defaults),
            context=execution.planner_context,
            provenance_requirements={
                "execution_run_id": execution.run_id,
                "response_id": execution.response_id,
                "javascript_tool_name": js_name,
            },
            services=(
                self.services_factory()
                if self.services_factory is not None
                else None
            )
        )
        
        try:
            result = tool.fn(invocation)
            if not isinstance(result, ToolResult):
                raise TypeError(f"{js_name!r} must return ToolResult.")

            record = repository.get_response_record(execution.response_id)
            if record is not None:
                for artifact in result.artifacts:
                    if artifact.id not in record.artifact_ids:
                        record.artifact_ids.append(artifact.id)
                repository.save_response_record(record)
                
            response = {
                "summary": result.metadata.get("answer_text", "")[:3000],
                "sources": [
                    {
                        "title": a.content.get("title") or a.content.get("source", {}).get("title"),
                        "url": a.content.get("url") or a.content.get("source", {}).get("url"),
                        "snippet": (
                            a.content.get("snippet")
                            or a.content.get("source", {}).get("snippet")
                            or a.content.get("source", {}).get("text")
                            or ""
                        )[:1000],
                        "artifact_id": a.id,
                    }
                    for a in result.artifacts
                    if a.kind == "web_source"
                ][:5],
                "metadata": dict(result.metadata),
            }

            trace.status = "completed"
            trace.completed_at = time.time()
            trace.result_summary = {
                "artifact_ids": [a.id for a in result.artifacts],
                "source_excerpt_count": len(result.source_excerpts),
                "metadata": dict(result.metadata),
            }
            repository.save_tool_call_trace(trace)
        except Exception as exc:
            trace.status = "failed"
            trace.completed_at = time.time()
            trace.error = f"{type(exc).__name__}: {exc}"
            repository.save_tool_call_trace(trace)
            raise

        if self.artifact_sink:
            for artifact in result.artifacts:
                self.artifact_sink(artifact)

        return response

@dataclass
class ExecutionBudget:
    deadline_monotonic: float
    remaining_operations: int
    remaining_tool_cost_usd: float | None = None
    _lock: Lock = field(default_factory=Lock, repr=False)

    def consume_tool_call(self, estimated_cost_usd: float | None) -> None:
        with self._lock:
            if time.monotonic() >= self.deadline_monotonic:
                raise JavaScriptExecutionError("Execution wall-time budget exhausted.")
            if self.remaining_operations <= 0:
                raise JavaScriptExecutionError("Execution operation budget exhausted.")
            if (
                estimated_cost_usd is not None
                and self.remaining_tool_cost_usd is not None
                and estimated_cost_usd > self.remaining_tool_cost_usd
            ):
                raise JavaScriptExecutionError("Execution tool-cost budget exhausted.")

            self.remaining_operations -= 1
            if estimated_cost_usd is not None and self.remaining_tool_cost_usd is not None:
                self.remaining_tool_cost_usd -= estimated_cost_usd
