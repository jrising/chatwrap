from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

MAX_SOURCE_CHARS = 20_000
VALIDATOR = Path(__file__).with_name("validate_plan.js")


def validate(source: str, *, deno_path: str = "deno") -> None:
    if not isinstance(source, str):
        raise TypeError("Plan source must be a string.")

    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError("Plan source is too large.")

    executable = shutil.which(deno_path)
    if executable is None:
        raise RuntimeError(f"Deno executable {deno_path!r} was not found.")

    try:
        result = subprocess.run(
            [
                executable,
                "run",
                "--quiet",
                "--no-prompt",
                str(VALIDATOR),
            ],
            input=source,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=10,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Plan validation timed out.") from exc

    if result.returncode != 0:
        detail = result.stderr.strip()[:2_000]
        raise ValueError(detail or "Plan validation failed.")
