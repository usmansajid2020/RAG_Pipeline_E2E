from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.chunking import ParsedSegment

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")


def _http_error(status: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status, detail=detail)


def _check_magic(extension: str, content: bytes) -> None:
    if extension == ".pdf" and not content.startswith(b"%PDF-"):
        raise _http_error(400, "The uploaded file does not look like a valid PDF.")
    if extension == ".docx" and not content.startswith(b"PK\x03\x04"):
        raise _http_error(400, "The uploaded file does not look like a valid DOCX document.")


def _markdown_segments(text: str) -> list[ParsedSegment]:
    segments: list[ParsedSegment] = []
    section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        if body:
            segments.append(ParsedSegment(body, section=section))
        buffer.clear()

    for line in text.splitlines():
        match = _HEADING.match(line.strip())
        if match:
            flush()
            section = match.group(2).strip()
            buffer.append(section)
        else:
            buffer.append(line)
    flush()
    return segments


def _docx_segments(content: bytes, max_uncompressed_bytes: int) -> list[ParsedSegment]:
    # DOCX is a ZIP container; bound expanded size before handing it to a parser.
    with ZipFile(BytesIO(content)) as archive:
        expanded = sum(info.file_size for info in archive.infolist())
        if expanded > max_uncompressed_bytes:
            raise _http_error(413, "The DOCX document expands beyond the configured limit.")
        if "word/document.xml" not in archive.namelist():
            raise _http_error(400, "The uploaded DOCX document is missing its main document part.")

    document = Document(BytesIO(content))
    segments: list[ParsedSegment] = []
    section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = "\n\n".join(buffer).strip()
        if body:
            segments.append(ParsedSegment(body, section=section))
        buffer.clear()

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style else ""
        if style.startswith("heading") or style == "title":
            flush()
            section = text
            buffer.append(text)
        else:
            buffer.append(text)
    flush()

    for table in document.tables:
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            segments.append(ParsedSegment("\n".join(rows), section=section or "Table"))
    return segments


def parse_bytes(
    filename: str,
    content: bytes,
    *,
    max_extracted_chars: int = 2_000_000,
    max_pdf_pages: int = 500,
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024,
) -> list[ParsedSegment]:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise _http_error(
            415,
            "Unsupported file type. Supported extensions: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
    if not content:
        raise _http_error(400, "Uploaded file is empty.")
    _check_magic(extension, content)

    try:
        if extension == ".pdf":
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise _http_error(400, "Encrypted PDFs are not supported.")
            if len(reader.pages) > max_pdf_pages:
                raise _http_error(413, "The PDF exceeds the configured page limit.")
            segments = []
            for index, page in enumerate(reader.pages, 1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    segments.append(ParsedSegment(page_text, page_number=index))
        elif extension == ".docx":
            segments = _docx_segments(content, max_docx_uncompressed_bytes)
        else:
            text = content.decode("utf-8-sig")
            segments = _markdown_segments(text) if extension == ".md" else [ParsedSegment(text)]
    except HTTPException:
        raise
    except (
        BadZipFile,
        PackageNotFoundError,
        PdfReadError,
        UnicodeDecodeError,
        ValueError,
    ) as error:
        raise _http_error(400, "Could not read the uploaded document.") from error

    segments = [segment for segment in segments if segment.text.strip()]
    if not segments:
        raise _http_error(400, "No readable text found in the uploaded document.")
    if sum(len(segment.text) for segment in segments) > max_extracted_chars:
        raise _http_error(413, "The extracted document text exceeds the configured limit.")
    return segments


async def read_upload(upload: UploadFile, max_bytes: int) -> bytes:
    content = await upload.read(max_bytes + 1)
    if not content:
        raise _http_error(400, "Uploaded file is empty.")
    if len(content) > max_bytes:
        raise _http_error(413, "Uploaded file exceeds the configured size limit.")
    return content


async def extract_segments(
    upload: UploadFile,
    max_bytes: int,
    *,
    max_extracted_chars: int = 2_000_000,
    max_pdf_pages: int = 500,
    max_docx_uncompressed_bytes: int = 50 * 1024 * 1024,
) -> list[ParsedSegment]:
    filename = Path((upload.filename or "").replace("\\", "/")).name
    content = await read_upload(upload, max_bytes)
    return parse_bytes(
        filename,
        content,
        max_extracted_chars=max_extracted_chars,
        max_pdf_pages=max_pdf_pages,
        max_docx_uncompressed_bytes=max_docx_uncompressed_bytes,
    )


async def extract_text(upload: UploadFile, max_bytes: int) -> str:
    """Backward-compatible helper returning joined extracted text."""
    segments = await extract_segments(upload, max_bytes)
    return "\n\n".join(segment.text for segment in segments)
