from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from fastapi import HTTPException, UploadFile
from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}


async def extract_text(upload: UploadFile, max_bytes: int) -> str:
    filename = Path((upload.filename or "").replace("\\", "/")).name
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                "Unsupported file type. Supported extensions: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    upload.file.seek(0)
    content = upload.file.read(max_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=413, detail="Uploaded file exceeds the configured size limit."
        )

    try:
        if extension == ".pdf":
            text = "\n".join(
                page.extract_text() or "" for page in PdfReader(BytesIO(content)).pages
            )
        elif extension == ".docx":
            document = Document(BytesIO(content))
            sections: list[str] = [
                paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
            ]
            for table in document.tables:
                for row in table.rows:
                    row_text = " | ".join(
                        cell.text.strip() for cell in row.cells if cell.text.strip()
                    )
                    if row_text:
                        sections.append(row_text)
            text = "\n".join(sections)
        else:
            text = content.decode("utf-8-sig")
    except (
        BadZipFile,
        PackageNotFoundError,
        PdfReadError,
        UnicodeDecodeError,
        ValueError,
    ) as error:
        raise HTTPException(
            status_code=400, detail=f"Could not read uploaded document: {error}"
        ) from error

    if not text.strip():
        raise HTTPException(
            status_code=400, detail="No readable text found in the uploaded document."
        )
    return text
