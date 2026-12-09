"""Evaluate the layer-spec strings in upstream model configs without ``eval``.

Upstream configs describe layers as Python expressions, for example
``conv_feature_layers = "[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2"``.
They come from the checkpoint being loaded, so ``eval`` on them runs whatever
code a checkpoint's config holds. ``ast.literal_eval`` refuses the ``+`` and
``*`` these strings use. :func:`literal_expr` accepts literals and those two
operators, and nothing else.

A checkpoint config can also try to exhaust memory or time with an expression
that is valid under these rules. Three limits apply to the whole expression:

* ``MAX_ITEMS`` items built in total, counting every constant and container
  once per place it appears after repetitions are expanded. A repetition is
  checked before it is built. This also bounds the hashing work of set
  members and dict keys, which follows the expanded size.
* ``MAX_DEPTH`` levels of nesting; a chain of ``n`` terms joined by ``+`` is
  ``n`` levels deep.
* ``MAX_SOURCE`` characters of source.

Real layer specs have a few dozen items and a few levels.
"""

import ast
from typing import Any, Tuple

MAX_ITEMS = 100_000
MAX_DEPTH = 100
MAX_SOURCE = 100_000

_NUMBER = (int, float, complex)
_SEQUENCE = (list, tuple)


class _Evaluator:
    """Evaluate one expression; ``spent`` counts the items built so far.

    Each step charges only the items it adds after expansion, so ``spent`` is
    the expanded size of everything built and is never counted twice.
    """

    def __init__(self):
        self.spent = 0

    def _charge(self, size: int) -> None:
        if size > MAX_ITEMS - self.spent:
            raise ValueError(f"more than {MAX_ITEMS} items in the expression")
        self.spent += size

    def value(self, node: ast.AST, depth: int = 0) -> Tuple[Any, int]:
        """Return the value of ``node`` and its expanded item count."""
        if depth >= MAX_DEPTH:
            raise ValueError(f"nested more than {MAX_DEPTH} levels")
        depth += 1
        if isinstance(node, ast.Constant):
            self._charge(1)
            return node.value, 1
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            items, size = [], 1
            for element in node.elts:
                item, item_size = self.value(element, depth)
                items.append(item)
                size += item_size
            self._charge(1)
            kind = {ast.Tuple: tuple, ast.List: list, ast.Set: set}[type(node)]
            return kind(items), size
        if isinstance(node, ast.Dict):
            if any(k is None for k in node.keys):
                raise ValueError("dict unpacking is not a literal")
            result, size = {}, 1
            for key_node, value_node in zip(node.keys, node.values):
                key, key_size = self.value(key_node, depth)
                item, item_size = self.value(value_node, depth)
                result[key] = item
                size += key_size + item_size
            self._charge(1)
            return result, size
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand, _ = self.value(node.operand, depth)
            if isinstance(operand, _NUMBER) and not isinstance(operand, bool):
                return (-operand if isinstance(node.op, ast.USub) else +operand), 1
            raise ValueError("unary minus or plus on a non-number")
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
            left, left_size = self.value(node.left, depth)
            right, right_size = self.value(node.right, depth)
            if isinstance(node.op, ast.Add):
                if isinstance(left, _SEQUENCE) and type(left) is type(right):
                    # the result shares both operands' items
                    self._charge(1)
                    return left + right, left_size + right_size - 1
                if _is_number(left) and _is_number(right):
                    return left + right, 1
            else:
                if isinstance(right, _SEQUENCE):
                    left, right, left_size = right, left, right_size
                if isinstance(left, _SEQUENCE) and type(right) is int:
                    count = max(right, 0)
                    # the copies beyond the first are new after expansion
                    self._charge((left_size - 1) * max(count - 1, 0))
                    return left * right, 1 + (left_size - 1) * count
                if _is_number(left) and _is_number(right):
                    return left * right, 1
        raise ValueError(f"not a literal expression: {type(node).__name__}")


def _is_number(value: Any) -> bool:
    return isinstance(value, _NUMBER) and not isinstance(value, bool)


def literal_expr(source: str) -> Any:
    """Return the value of ``source``, a literal or literals joined by + and *.

    Raises:
        ValueError: If ``source`` holds anything else, such as a name, a call
            or an attribute, or exceeds ``MAX_ITEMS``, ``MAX_DEPTH`` or
            ``MAX_SOURCE``.
    """
    if len(source) > MAX_SOURCE:
        raise ValueError(f"longer than {MAX_SOURCE} characters")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as e:
        raise ValueError(f"not a literal expression: {source[:80]!r}") from e
    try:
        return _Evaluator().value(tree.body)[0]
    except RecursionError as e:
        raise ValueError(f"nested more than {MAX_DEPTH} levels") from e
    except (TypeError, OverflowError) as e:
        # an unhashable set member or dict key, or a repeat count that does
        # not fit in an index
        raise ValueError(f"not a literal expression: {source[:80]!r}") from e
