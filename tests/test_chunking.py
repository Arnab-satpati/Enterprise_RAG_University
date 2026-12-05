"""Tests for the ingestion text chunker."""

from app.ingestion.chunking.splitter import chunk_text


def test_chunk_text_splits_long_single_line():
    text = "word " * 2000

    chunks = chunk_text(text, chunk_size=500)

    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_chunk_text_handles_single_newlines():
    text = "\n".join(f"line {index}" for index in range(100))

    chunks = chunk_text(text, chunk_size=200)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_chunk_text_hard_splits_unbroken_text():
    text = "a" * 2000

    chunks = chunk_text(text, chunk_size=500)

    assert len(chunks) == 4
    assert all(len(chunk) <= 500 for chunk in chunks)
