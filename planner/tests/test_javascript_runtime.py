import pytest

from planner.javascript.runtime import extract_plan, PlanStreamSplitter


def test_extract_plan_returns_visible_text_and_plan():
    text, plan = extract_plan(
        "I will investigate.\n\n"
        "```plan\n"
        "async function main(input) {\n"
        "  return {ok: true};\n"
        "}\n"
        "```"
    )

    assert text == "I will investigate."
    assert plan is not None
    assert "async function main(input)" in plan.source


def test_extract_plan_without_plan_preserves_text_exactly():
    original = "  Ordinary answer.\n\n"
    text, plan = extract_plan(original)
    assert text == original
    assert plan is None


def test_extract_plan_rejects_multiple_plans():
    with pytest.raises(ValueError, match="multiple plan blocks"):
        extract_plan(
            "```plan\nasync function main(input) { return 1; }\n```\n"
            "```plan\nasync function main(input) { return 2; }\n```"
        )


@pytest.mark.parametrize("source", [
    "async function main(input) { return eval('1'); }",
    "async function main(input) { return await fetch('https://x'); }",
    "async function main(input) { while (true) {} }",
    "async function notMain(input) { return {}; }",
])
def test_extract_plan_rejects_forbidden_or_invalid_source(source):
    with pytest.raises(ValueError):
        extract_plan(f"```plan\n{source}\n```")


def test_extract_plan_preserves_text_outside_plan():
    text, plan = extract_plan(
        "Before.\n"
        "```plan\nasync function main(input) { return {}; }\n```\n"
        "After."
    )
    assert text == "Before.\n\nAfter."
    assert plan is not None

def test_splitter_hides_plan_split_across_chunks():
    splitter = PlanStreamSplitter()
    visible = []

    for chunk in (
        "Hello.\n\n```pl",
        "an\nasync function main(input) { return {ok: true}; }\n```",
    ):
        visible.extend(splitter.feed(chunk))

    text, plan = splitter.finish()

    assert "".join(visible) == "Hello."
    assert text == "Hello."
    assert plan is not None
