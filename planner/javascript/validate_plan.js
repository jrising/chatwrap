import { parse } from "npm:acorn@8.14.0";

const MAX_SOURCE_CHARS = 20_000;

const forbiddenIdentifiers = new Set([
  "require", "eval", "Function", "WebAssembly",
  "process", "globalThis", "Deno", "Bun",
  "setTimeout", "setInterval",
]);

const forbiddenNodes = new Set([
  "ImportDeclaration",
  "ImportExpression",
  "ExportNamedDeclaration",
  "ExportDefaultDeclaration",
  "ExportAllDeclaration",
  "WhileStatement",
  "DoWhileStatement",
]);

function reject(message, node) {
  const location = node?.loc?.start;
  const suffix = location
    ? ` at line ${location.line}, column ${location.column + 1}`
    : "";
  throw new Error(message + suffix);
}

// Property names are not variable references:
// obj.process and { process: value } are allowed.
// obj[process] and { process } still undergo identifier checks.
function isLiteralPropertyName(parent, key) {
  if (!parent) return false;

  if (
    parent.type === "MemberExpression" &&
    key === "property" &&
    !parent.computed
  ) {
    return true;
  }

  return (
    ["Property", "MethodDefinition", "PropertyDefinition"]
      .includes(parent.type) &&
    key === "key" &&
    !parent.computed &&
    !parent.shorthand
  );
}

function validate(source) {
  // Count Unicode code points, matching Python's len(str).
  if ([...source].length > MAX_SOURCE_CHARS) {
    throw new Error("Plan source is too large.");
  }

  const ast = parse(source, {
    ecmaVersion: 2022,
    sourceType: "script",
    locations: true,
  });

  const mains = ast.body.filter(
    node =>
      node.type === "FunctionDeclaration" &&
      node.id?.name === "main"
  );

  const main = mains[0];
  if (
    mains.length !== 1 ||
    !main.async ||
    main.generator ||
    main.params.length !== 1 ||
    main.params[0].type !== "Identifier" ||
    main.params[0].name !== "input"
  ) {
    throw new Error(
      "Plan must define exactly one top-level async function main(input)."
    );
  }

  // Iterative traversal avoids recursive-walker stack exhaustion.
  const stack = [{ node: ast, parent: null, key: null }];

  while (stack.length) {
    const { node, parent, key } = stack.pop();

    if (forbiddenNodes.has(node.type)) {
      reject(`Forbidden syntax: ${node.type}`, node);
    }

    if (
      node.type === "Identifier" &&
      forbiddenIdentifiers.has(node.name) &&
      !isLiteralPropertyName(parent, key)
    ) {
      reject(`Forbidden identifier: ${node.name}`, node);
    }

    for (const [childKey, value] of Object.entries(node)) {
      if (childKey === "loc") continue;

      const children = Array.isArray(value) ? value : [value];
      for (const child of children) {
        if (child && typeof child.type === "string") {
          stack.push({
            node: child,
            parent: node,
            key: childKey,
          });
        }
      }
    }
  }
}

try {
  const source = await new Response(Deno.stdin.readable).text();
  validate(source);
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  Deno.exit(1);
}
