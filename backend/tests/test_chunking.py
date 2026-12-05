import pytest

from app.chunking import split_text


def test_split_text_normalizes_whitespace_and_preserves_overlap():
    chunks = split_text("one two three four five six", chunk_size=12, chunk_overlap=4)

    assert chunks == ["one two", "two three", "three four", "four five", "five six"]


def test_split_text_rejects_overlap_at_least_chunk_size():
    with pytest.raises(ValueError, match="smaller than chunk_size"):
        split_text("some text", chunk_size=10, chunk_overlap=10)
