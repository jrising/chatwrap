from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from threading import Lock, Thread
from queue import Queue, Empty
import time
import uuid
import json
import shutil
import subprocess
from pathlib import Path
import re
from typing import Any, Iterator

from ..persistence import PlannerRepository
from ..registry import Registry
from ..types import JavaScriptPlan, ExecutionRun, PlannerContext, ToolInvocation, ToolResult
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
        # Preserve ordinary visible model output exactly.
        return text, None

    match = matches[0]
    source = match.group(1).strip()
    validate(source)

    # Exactly one plan is removed; all remaining text is visible output.
    visible_text = text[:match.start()] + text[match.end():]
    return visible_text.rstrip(), JavaScriptPlan(source)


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
            return self.visible_text, None

        # Reuse the canonical parser/validator. Any content after the closing
        # fence causes rejection because plans must be terminal footers.
        _, plan = extract_plan("```plan\n" + "".join(self._plan_parts))
        if plan is None:  # Defensive; extract_plan should either return a plan or raise.
            raise ValueError("Incomplete JavaScript plan footer.")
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
    def __init__(self, registry=None, *, tool_executor=None, deno_path: str = "deno"):
        self.registry = registry
        self.tool_executor = tool_executor
        self.deno_path = deno_path
        
    def execute(
        self,
        plan: JavaScriptPlan,
        input: dict[str, Any],
        context: Any = None,
    ) -> Any:
        validate(plan.source)

        if shutil.which(self.deno_path) is None:
            raise RuntimeError(
                f"Deno executable {self.deno_path!r} was not found. "
                "Install Deno before executing JavaScript plans."
            )

        worker = Path(__file__).with_name("worker.js")
        request = {
            "source": plan.source,
            "input": input,
            "max_output_bytes": plan.max_output_bytes,
        }

        process = subprocess.Popen(
            [
                self.deno_path, "run",
                "--quiet",
                "--no-prompt",
                str(worker),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        try:
            stdout, stderr = process.communicate(
                json.dumps(request),
                timeout=plan.max_wall_time_s,
            )

            if process.returncode != 0:
                diagnostic = (stderr or "").strip()[:4_000]
                raise JavaScriptExecutionError(
                    f"Deno worker exited with status {process.returncode}: {diagnostic}"
                )

        except subprocess.TimeoutExpired as exc:
            process.kill()
            process.wait()
            raise JavaScriptExecutionError(
                f"JavaScript plan exceeded {plan.max_wall_time_s}s wall-time budget."
            ) from exc

        if process.returncode != 0:
            raise JavaScriptExecutionError(
                f"Deno worker exited with status {process.returncode}."
            )

        try:
            response = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise JavaScriptExecutionError(
                "Deno worker returned invalid JSON protocol output."
            ) from exc

        if not response.get("ok"):
            error = response.get("error", {})
            raise JavaScriptExecutionError(
                f"{error.get('type', 'JavaScriptError')}: "
                f"{error.get('message', 'unknown error')}"
            )

        return response["result"]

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
    ) -> None:
        self.registry = registry
        self.artifact_sink = artifact_sink

    def execute(
        self,
        *,
        js_name: str,
        arguments: dict[str, Any],
        execution: JavaScriptExecutionContext,
        call_id: str,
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
        result = tool.fn(ToolInvocation(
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
        ))
        if not isinstance(result, ToolResult):
            raise TypeError(f"{js_name!r} must return ToolResult.")

        if self.artifact_sink:
            for artifact in result.artifacts:
                self.artifact_sink(artifact)

        return {
            "artifacts": [
                {"id": artifact.id, "kind": artifact.kind}
                for artifact in result.artifacts
            ],
            "source_excerpts": [
                {
                    "id": excerpt.id,
                    "text": excerpt.text,
                    "title": excerpt.title,
                    "locator": excerpt.locator,
                }
                for excerpt in result.source_excerpts
            ],
            "metadata": dict(result.metadata),
        }
