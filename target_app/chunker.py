from pydantic import BaseModel


class Chunk(BaseModel):
    doc_id: str
    chunk_id: str  # "<doc_id>#<index>"
    text: str
    start: int
    end: int


def chunk_text(doc_id: str, text: str, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")
    if not text.strip():
        return []

    step = chunk_size - chunk_overlap
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(
            Chunk(
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{len(chunks)}",
                text=text[start:end],
                start=start,
                end=end,
            )
        )
        if end == len(text):
            break
        start += step
    return chunks
