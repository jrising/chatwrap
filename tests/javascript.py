import pytest

from chatwrap.planner.javascript.validate import validate


@pytest.mark.parametrize("source", [
    'async function main(input) { return "export"; }',
    'async function main(input) { /* do export */ return input; }',
    'async function main(input) { return { process: "ok" }; }',
    'async function main(input) { return `import ${input.name}`; }',
])
def test_valid_plans(source):
    validate(source)


@pytest.mark.parametrize("source", [
    '// async function main(input)',
    'function main(input) { return input; }',
    'async function main(other) { return other; }',
    'async function main(input) { return eval("1"); }',
    'async function main(input) { return import("./other.js"); }',
    'async function main(input) { while (true) {} }',
])
def test_invalid_plans(source):
    with pytest.raises(ValueError):
        validate(source)
