"""These tests are the spec for chunk_text. They fail until you implement it —
that's intentional: green tests = Hour 1 core logic done."""
from app.ingest import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", chunk_size=500) == ["hello world"]


def test_no_chunk_exceeds_chunk_size():
    text = "word " * 400
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert chunks
    assert all(len(c) <= 200 for c in chunks)


def test_chunks_overlap():
    text = "".join(str(i % 10) for i in range(1000))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    # The end of chunk 1 reappears at the start of chunk 2.
    assert chunks[0][-40:] == chunks[1][:40]
