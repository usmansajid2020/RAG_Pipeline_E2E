from io import BytesIO

import pytest
from docx import Document
from fastapi import HTTPException, UploadFile

from app.parsing import extract_text


@pytest.mark.asyncio
async def test_extracts_plain_text_and_word_documents():
    text_upload = UploadFile(
        filename="notes.txt",
        file=BytesIO(b"\xef\xbb\xbfHello from a text document."),
    )
    assert await extract_text(text_upload, max_bytes=1024) == "Hello from a text document."

    word_file = BytesIO()
    word_document = Document()
    word_document.add_paragraph("Hello from a Word document.")
    word_document.save(word_file)
    word_file.seek(0)
    word_upload = UploadFile(filename="notes.docx", file=word_file)
    assert await extract_text(word_upload, max_bytes=100_000) == "Hello from a Word document."


@pytest.mark.asyncio
async def test_extract_text_rejects_files_over_limit():
    upload = UploadFile(filename="notes.txt", file=BytesIO(b"too large"))

    with pytest.raises(HTTPException) as error:
        await extract_text(upload, max_bytes=4)

    assert error.value.status_code == 413
