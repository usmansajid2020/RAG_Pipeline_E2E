def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = normalized.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunks.append(normalized[start:end].strip())
        if end == len(normalized):
            break
        next_start = max(start + 1, end - chunk_overlap)
        previous_space = normalized.rfind(" ", start, next_start + 1)
        if previous_space >= start:
            next_start = previous_space + 1
        else:
            next_space = normalized.find(" ", next_start, end)
            next_start = next_space + 1 if next_space >= 0 else end
        start = next_start
    return chunks
