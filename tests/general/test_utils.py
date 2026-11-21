import pytest

from pynteract_agent.utils import truncate_middle


def test_truncate_middle_keeps_both_ends():
    result = truncate_middle("abcdefghijklmnopqrstuvwxyz", 10)

    assert result == "abcde…wxyz"
    assert len(result) == 10


def test_truncate_middle_leaves_short_text_unchanged():
    assert truncate_middle("short", 10) == "short"


def test_truncate_middle_rejects_negative_limits():
    with pytest.raises(ValueError, match="max_length"):
        truncate_middle("text", -1)


def test_truncate_middle_accepts_an_empty_result():
    assert truncate_middle("text", 0) == ""


def test_truncate_middle_can_return_only_the_marker():
    assert truncate_middle("text", 1) == "…"
