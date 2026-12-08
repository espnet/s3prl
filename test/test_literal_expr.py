"""Test that layer-spec strings from checkpoint configs evaluate without eval."""

import pytest

from s3prl.util.literal_expr import MAX_ITEMS, literal_expr


@pytest.mark.parametrize(
    "source,expected",
    [
        (
            "[(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2",
            [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2,
        ),
        ("[(512, 2, 2)] * 2 + [(512, 2, 1)]", [(512, 2, 2)] * 2 + [(512, 2, 1)]),
        ("2 * [(1, 2)]", [(1, 2)] * 2),
        ("[0.1, -2, +3]", [0.1, -2, 3]),
        ("{'a': (1, 2), 'b': None}", {"a": (1, 2), "b": None}),
        (" [1] ", [1]),
    ],
)
def test_evaluates_layer_specs(source, expected):
    assert literal_expr(source) == expected


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os').system('true')",
        "().__class__.__bases__",
        "open('x')",
        "x",
        "[i for i in range(3)]",
        "lambda: 0",
        "[0] * 10**9",
        f"[0] * {MAX_ITEMS + 1}",
        "[0] + (1,)",
        "'a' * 3",
        "[1",
    ],
)
def test_refuses_anything_but_literals_plus_and_times(source):
    with pytest.raises(ValueError):
        literal_expr(source)
