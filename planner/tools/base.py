"""
Tool protocol and normalized typed tool-result contract.

Tools are executable capabilities. In the initial synchronous system they may
be invoked directly by a responder. In the workflow system they are executed
as Operations and yield Artifacts. Tool interfaces should therefore avoid
assuming that their primary result is user-visible text.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..types import (
    Artifact, PlannerContext, Provenance, SourceExcerpt, ToolConfig,
    ToolInvocation, ToolResult,
)

ToolCallable = Callable[[ToolInvocation], ToolResult]

@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: ToolCallable
    config: ToolConfig
    quality_prior: float | None = None
    cost_estimate: float | None = None
    version: str = "1"
