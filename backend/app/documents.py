from io import BytesIO
from pathlib import Path

import fitz
from fastapi import HTTPException, UploadFile

from app.config import MAX_FILE_BYTES, MAX_FILES, MAX_TEXT_CHARS
from app.preprocessing import clean_text


async def extract_uploaded_documents(files: list[UploadFile]) -> list[dict[str, str]]:
    if not files:
        raise HTTPException(status_code=422, detail="Choose at least one PDF or TXT file.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"You can upload at most {MAX_FILES} files at once.")

    documents: list[dict[str, str]] = []
    total_chars = 0
    for upload in files:
        name = Path(upload.filename or "document").name
        suffix = Path(name).suffix.lower()
        if suffix not in {".pdf", ".txt"}:
            raise HTTPException(status_code=415, detail=f"{name}: only PDF and TXT files are supported.")
        data = await upload.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            limit_mb = MAX_FILE_BYTES / (1024 * 1024)
            raise HTTPException(status_code=413, detail=f"{name}: file exceeds the {limit_mb:g} MB upload limit.")
        if not data:
            raise HTTPException(status_code=422, detail=f"{name}: file is empty.")

        try:
            if suffix == ".txt":
                text = data.decode("utf-8-sig")
            else:
                with fitz.open(stream=BytesIO(data), filetype="pdf") as pdf:
                    if pdf.is_encrypted:
                        raise HTTPException(status_code=422, detail=f"{name}: encrypted PDFs are not supported.")
                    text = "\n".join(page.get_text("text") for page in pdf)
        except HTTPException:
            raise
        except (UnicodeDecodeError, fitz.FileDataError, fitz.EmptyFileError, RuntimeError) as error:
            raise HTTPException(status_code=422, detail=f"{name}: could not read this file ({error}).") from error

        text = clean_text(text)
        if not text:
            raise HTTPException(
                status_code=422,
                detail=f"{name}: no readable text was found. Scanned PDFs require OCR and are not supported.",
            )
        total_chars += len(text)
        if total_chars > MAX_TEXT_CHARS:
            raise HTTPException(status_code=413, detail="Combined extracted text exceeds the 200,000 character limit.")
        documents.append({"name": name, "text": text})
    return documents
