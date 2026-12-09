"""Test that layer-spec strings from checkpoint configs evaluate without eval."""

import pytest

from s3prl.util.literal_expr import MAX_DEPTH, MAX_ITEMS, literal_expr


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
        ("[[0] * 60000]", [[0] * 60000]),
        (" + ".join(["[(1, 1)]"] * 90), [(1, 1)] * 90),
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
        "-'a'",
        "{[1]}",
        "{[1]: 2}",
        "{(1, [2])}",
        "[] * 100000000000000000000",
        "() * -100000000000000000000",
        "(" * 5000 + "1" + ")" * 5000,
    ],
)
def test_refuses_anything_but_literals_plus_and_times(source):
    with pytest.raises(ValueError):
        literal_expr(source)


def test_the_item_limit_covers_the_whole_expression():
    # each repetition is under the limit; together they are not
    many = "[" + ", ".join(["[0] * 60000"] * 2) + "]"
    with pytest.raises(ValueError, match="items"):
        literal_expr(many)


def test_nested_repetition_is_refused_before_it_is_built_or_hashed():
    # 10**15 leaves after expansion; building or hashing it would not finish
    with pytest.raises(ValueError, match="items"):
        literal_expr("{(((0,) * 100000,) * 100000,) * 100000}")


@pytest.mark.parametrize(
    "source",
    [
        " + ".join(["[(1, 1, 1)]"] * 1000),
        "[" * (MAX_DEPTH + 1) + "]" * (MAX_DEPTH + 1),
    ],
)
def test_deep_nesting_raises_value_error_not_recursion_error(source):
    with pytest.raises(ValueError, match="nested"):
        literal_expr(source)
