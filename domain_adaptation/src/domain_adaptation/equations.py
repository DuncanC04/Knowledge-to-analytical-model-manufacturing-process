"""Restricted equation grammar and coefficient-independent structure comparison."""

import ast
from dataclasses import dataclass
from hashlib import sha256
from operator import add, mul, sub

import numpy as np


OPERATORS = {
    ast.Add: add, ast.Sub: sub, ast.Mult: mul,
    ast.Div: np.divide, ast.Pow: np.power,
}
FUNCTIONS = {
    "exp": np.exp, "log": np.log, "log1p": np.log1p, "sqrt": np.sqrt,
    "abs": np.abs, "sin": np.sin, "cos": np.cos, "tanh": np.tanh,
}


@dataclass(frozen=True)
class Equation:
    expression: str
    inputs: tuple[str, ...]
    parameters: tuple[str, ...]
    tree: ast.AST
    structure: tuple
    features: frozenset

    @property
    def identifier(self):
        return sha256(ast.dump(self.tree).encode()).hexdigest()[:20]

    def predict(self, points, coefficients):
        values = dict(zip(self.inputs, np.asarray(points, dtype=float).T, strict=True))
        values.update(zip(self.parameters, coefficients, strict=True))

        def evaluate(node):
            match node:
                case ast.Name(id=name):
                    return values[name]
                case ast.Constant(value=value):
                    return float(value)
                case ast.UnaryOp(op=ast.USub(), operand=operand):
                    return -evaluate(operand)
                case ast.UnaryOp(operand=operand):
                    return evaluate(operand)
                case ast.BinOp(op=op, left=left, right=right):
                    return OPERATORS[type(op)](evaluate(left), evaluate(right))
                case ast.Call(func=ast.Name(id=name), args=[arg]):
                    return FUNCTIONS[name](evaluate(arg))
            raise RuntimeError("Unexpected parsed node")

        with np.errstate(all="ignore"):
            return np.broadcast_to(evaluate(self.tree), (len(points),))


def parse_equation(expression, inputs, max_parameters):
    if len(expression) > 1000:
        raise ValueError("Expression is too long")
    expression = expression.strip()
    try:
        tree = ast.parse(expression, mode="eval").body
    except SyntaxError as error:
        raise ValueError("Invalid expression syntax") from error
    if sum(1 for _ in ast.walk(tree)) > 150:
        raise ValueError("Expression tree is too large")
    allowed_parameters = {f"a{i}" for i in range(max_parameters)}
    inputs = tuple(inputs)
    used_inputs = set()
    parameters = set()
    features = set()

    def canonical(node):
        match node:
            case ast.Name(id=name) if name in inputs:
                used_inputs.add(name)
                result = ("input", name)
            case ast.Name(id=name) if name in allowed_parameters:
                parameters.add(name)
                return ("coefficient",)
            case ast.Constant(value=value) if type(value) in (int, float):
                if not np.isfinite(float(value)) or abs(value) > 1e12:
                    raise ValueError("Invalid numeric constant")
                return ("number", float(value))
            case ast.UnaryOp(op=ast.UAdd(), operand=operand):
                return canonical(operand)
            case ast.UnaryOp(op=ast.USub(), operand=operand):
                result = ("negate", canonical(operand))
            case ast.BinOp(op=op, left=left, right=right) if type(op) in OPERATORS:
                kind = type(op).__name__
                children = [canonical(left), canonical(right)]
                if isinstance(op, (ast.Add, ast.Mult)):
                    children = sorted(
                        (term for child in children
                         for term in (child[1:] if child[0] == kind else (child,))),
                        key=repr,
                    )
                result = (kind, *children)
            case ast.Call(func=ast.Name(id=name), args=[arg], keywords=[]) if name in FUNCTIONS:
                result = (name, canonical(arg))
            case _:
                raise ValueError("Expression includes unsupported syntax")
        features.add(result)
        return result

    structure = canonical(tree)
    if not used_inputs:
        raise ValueError("Equation must depend on a configured input")
    return Equation(expression, inputs, tuple(sorted(parameters)), tree, structure, frozenset(features))
