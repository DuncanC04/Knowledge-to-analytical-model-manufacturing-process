"""Compare equation generation using a synthetic process and the OpenAI API."""

import ast
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODELS = {
    "gpt-4o-mini": (0.15, 0.60, {}),
    "gpt-6-luna": (0.10, 0.50, {"reasoning": {"effort": "none"}}),
}
PROMPT = (
    "Propose exactly eight structurally distinct analytical expressions for a "
    "synthetic machining removal rate. The dimensionless inputs energy, frequency, "
    "speed and flow range from 1 to 2. In this hypothetical process, energy and "
    "frequency increase delivered power, higher speed reduces exposure, and flow "
    "can saturate debris removal. Use only those input names, coefficients a0 "
    "through a7, numeric constants, parentheses, +, -, *, /, and **. "
    "Use at least one fitted coefficient in each expression. "
    "Give a one-sentence physical interpretation for each candidate."
)
INPUTS = {"energy", "frequency", "speed", "flow"}
PARAMETERS = {f"a{i}" for i in range(8)}
SCHEMA = {
    "type": "object",
    "properties": {
        "equations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                    "interpretation": {"type": "string"},
                },
                "required": ["expression", "interpretation"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["equations"],
    "additionalProperties": False,
}


def signature(node):
    """Screen syntax and collapse obvious reordered or renamed duplicates."""
    match node:
        case ast.Name(id=name) if name in INPUTS:
            return name
        case ast.Name(id=name) if name in PARAMETERS:
            return "parameter"
        case ast.Constant(value=value) if type(value) in (float, int):
            return repr(value)
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            return f"{type(node.op).__name__}({signature(operand)})"
        case ast.BinOp(op=ast.Add() | ast.Sub() | ast.Mult() | ast.Div() | ast.Pow()):
            operands = [signature(node.left), signature(node.right)]
            if isinstance(node.op, (ast.Add, ast.Mult)):
                operands.sort()
            return f"{type(node.op).__name__}({','.join(operands)})"
        case _:
            raise ValueError("Unsupported equation syntax")


def score(equations):
    valid = 0
    unique = set()
    for equation in equations:
        try:
            tree = ast.parse(equation["expression"], mode="eval")
            structure = signature(tree.body)
        except (SyntaxError, ValueError):
            continue
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        if names & INPUTS and names & PARAMETERS and equation["interpretation"].strip():
            valid += 1
            unique.add(structure)
    return valid, len(unique)


def compare(model, key):
    input_rate, output_rate, options = MODELS[model]
    body = {
        "model": model,
        "input": PROMPT,
        "max_output_tokens": 1800,
        "store": False,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "equation_candidates",
                "strict": True,
                "schema": SCHEMA,
            }
        },
        **options,
    }
    request = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=60) as reply:
            response = json.load(reply)
    except HTTPError as error:
        return {"model": model, "error": f"HTTP {error.code}"}
    except (URLError, TimeoutError):
        return {"model": model, "error": "Connection failed"}
    usage = response["usage"]
    cost = (usage["input_tokens"] * input_rate + usage["output_tokens"] * output_rate) / 1e6
    result = {
        "model": response["model"],
        "status": response["status"],
        "usage": usage,
        "estimated_usd": cost,
    }
    for item in response["output"]:
        for content in item.get("content", []):
            if content["type"] == "output_text" and response["status"] == "completed":
                equations = json.loads(content["text"])["equations"]
                valid, unique = score(equations)
                result.update(
                    returned=len(equations),
                    syntax_valid=valid,
                    distinct_signatures=unique,
                    estimated_usd_per_distinct=cost / unique if unique else None,
                    equations=equations,
                )
    return result


if __name__ == "__main__":
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY is unavailable.")
    results = [compare(model, key) for model in MODELS]
    print(json.dumps(results, indent=2))
    raise SystemExit(any("equations" not in result for result in results))
