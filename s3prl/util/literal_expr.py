"""Evaluate the layer-spec strings in upstream model configs without ``eval``.

Upstream configs describe layers as Python expressions, for example
``conv_feature_layers = "[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2"``.
They come from the checkpoint being loaded, so ``eval`` on them runs whatever
code a checkpoint's config holds. ``ast.literal_eval`` refuses the ``+`` and
``*`` these strings use. :func:`literal_expr` accepts literals and those two
operators, and nothing else.
"""

import ast
from typing import Any

# A repetition such as "[0] * 10**9" is accepted by the grammar but would
# exhaust memory; real layer specs have a few dozen entries.
MAX_ITEMS = 100_000

_NUMBER = (int, float, complex)


def _value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items = [_value(e) for e in node.elts]
        return {ast.Tuple: tuple, ast.List: list, ast.Set: set}[type(node)](items)
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise ValueError("dict unpacking is not a literal")
        return {_value(k): _value(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        operand = _value(node.operand)
        if isinstance(operand, _NUMBER) and not isinstance(operand, bool):
            return -operand if isinstance(node.op, ast.USub) else +operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
        left, right = _value(node.left), _value(node.right)
        if isinstance(node.op, ast.Add):
            if isinstance(left, (list, tuple)) and type(left) is type(right):
                if len(left) + len(right) > MAX_ITEMS:
                    raise ValueError(f"more than {MAX_ITEMS} items")
                return left + right
            if isinstance(left, _NUMBER) and isinstance(right, _NUMBER):
                return left + right
        else:
            if isinstance(right, (list, tuple)):
                left, right = right, left
            if isinstance(left, (list, tuple)) and type(right) is int:
                if len(left) * max(right, 0) > MAX_ITEMS:
                    raise ValueError(f"more than {MAX_ITEMS} items")
                return left * right
            if isinstance(left, _NUMBER) and isinstance(right, _NUMBER):
                return left * right
    raise ValueError(f"not a literal expression: {ast.dump(node)[:80]}")


def literal_expr(source: str) -> Any:
    """Return the value of ``source``, a literal or literals joined by + and *.

    Raises:
        ValueError: If ``source`` holds anything else, such as a name, a call
            or an attribute.
    """
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"not a literal expression: {source!r}") from e
    return _value(tree.body)
