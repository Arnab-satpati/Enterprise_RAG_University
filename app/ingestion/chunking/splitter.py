import re
from typing import List

import logfire


def _split_long_segment(segment: str, chunk_size: int) -> List[str]:
    if len(segment) <= chunk_size:
        return [segment]

    pieces = []
    for sentence in re.split(r"(?<=[.!?])\s+", segment):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= chunk_size:
            pieces.append(sentence)
            continue
        while len(sentence) > chunk_size:
            cut = sentence.rfind(" ", 0, chunk_size)
            if cut <= 0:
                cut = chunk_size
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)
    return pieces


def chunk_text(text: str, chunk_size: int = 1500) -> List[str]:
    """
    Splits text into paragraph- and sentence-aware chunks without exceeding chunk_size.
    """
    with logfire.span("✂️ Text Chunking", text_length=len(text)):
        if not text.strip():
            return []

        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        segments = [segment.strip() for segment in re.split(r"\n\s*\n|\n", normalized) if segment.strip()]

        chunks = []
        current_chunk = ""

        for segment in segments:
            for piece in _split_long_segment(segment, chunk_size):
                if not piece:
                    continue
                if not current_chunk:
                    current_chunk = piece
                elif len(current_chunk) + len(piece) + 2 <= chunk_size:
                    current_chunk = f"{current_chunk}\n\n{piece}"
                else:
                    chunks.append(current_chunk)
                    current_chunk = piece

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        valid_chunks = [chunk for chunk in chunks if chunk.strip()]
        logfire.info(f"Generated {len(valid_chunks)} chunks")
        return valid_chunks
