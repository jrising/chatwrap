from __future__ import annotations
import re

MAX_SOURCE_CHARS = 20_000
FORBIDDEN = re.compile(
    r"\b(import|export|require|eval|Function|WebAssembly|"
    r"process|globalThis|Deno|Bun|fetch|XMLHttpRequest|"
    r"setTimeout|setInterval|while|do)\b"
)

def validate(source: str) -> None:
    if len(source) > MAX_SOURCE_CHARS:
        raise ValueError("Plan source is too large.")
    if not re.search(r"async\s+function\s+main\s*\(\s*input\s*\)", source):
        raise ValueError("Plan must define async function main(input).")
    if FORBIDDEN.search(source):
        raise ValueError("Plan contains a forbidden capability.")
