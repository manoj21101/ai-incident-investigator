from target_app.chunker import chunk_text
import itertools

TEXT = "abcdefghij" * 10  # 100 chars


def test_short_text_is_one_chunk():
    chunks = chunk_text("d", "hello", chunk_size=64, chunk_overlap=8)
    assert len(chunks) == 1
    assert chunks[0].text == "hello"


def test_empty_text_gives_no_chunks():
    assert chunk_text("d", "   ", chunk_size=64, chunk_overlap=8) == []


def test_offsets_match_text_and_cover_everything():
    chunks = chunk_text("d", TEXT, chunk_size=30, chunk_overlap=10)
    for c in chunks:
        assert TEXT[c.start:c.end] == c.text
    assert chunks[0].start == 0
    assert chunks[-1].end == len(TEXT)


def test_overlap_between_consecutive_chunks():
    chunks = chunk_text("d", TEXT, chunk_size=30, chunk_overlap=10)
    for a, b in itertools.pairwise(chunks):
        assert b.start == a.start + 20  # step = size - overlap
        assert a.text[-10:] == b.text[:10]


def test_chunk_ids_are_unique_and_stable():
    ids = [c.chunk_id for c in chunk_text("d", TEXT, 30, 10)]
    assert len(ids) == len(set(ids))
    assert ids == [c.chunk_id for c in chunk_text("d", TEXT, 30, 10)]
