"""Check that the source MRDA tags keep floor holding and floor grabbing distinct."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(("source_tag", "expected"), [
    ("b", "backchannel"),
    ("fg", "floor_grab"),
    ("s^fg.%-", "floor_grab"),
    ("s.%-", "interrupted"),
    ("s.%--", None),
    ("s^fh", None),
    ("b^fg", None),
])
def test_icsi_floor_tags(monkeypatch, source_tag, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments" / "phosphor-prism"))
    from inventory_icsi_floor_acts import category

    assert category(source_tag) == expected
