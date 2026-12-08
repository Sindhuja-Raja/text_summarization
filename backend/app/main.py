from io import BytesIO
import logging

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from app.config import MAX_TEXT_CHARS, MODELS, SUMMARY_LENGTHS
from app.documents import extract_uploaded_documents
from app.evaluation import evaluate_summaries
from app.extractive import summarize_extractive
from app.preprocessing import clean_text, split_sentences, unique_sentences
from app.transformer import summarize_abstractive

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Context-Aware Multi-Document Summarizer", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class DocumentInput(BaseModel):
    name: str = "Pasted text"
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class SummarizeRequest(BaseModel):
    documents: list[DocumentInput] = Field(min_length=1, max_length=10)
    method: str = "both"
    length: str = "medium"
    model: str = "distilbart"
    reference: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)
    include_bertscore: bool = False


class DownloadRequest(BaseModel):
    summary: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    format: str


@app.get("/api/health")
def health():
    return {"status": "ok", "models": {key: value.model_id for key, value in MODELS.items()}}


@app.post("/api/extract")
async def extract(files: list[UploadFile] = File(...)):
    documents = await extract_uploaded_documents(files)
    return {"documents": documents}


@app.post("/api/summarize")
def summarize(request: SummarizeRequest):
    if request.method not in {"both", "extractive", "abstractive"}:
        raise HTTPException(status_code=422, detail="Method must be both, extractive, or abstractive.")
    if request.length not in SUMMARY_LENGTHS:
        raise HTTPException(status_code=422, detail="Length must be short, medium, or long.")
    if request.model not in MODELS:
        raise HTTPException(status_code=422, detail=f"Model must be one of: {', '.join(MODELS)}.")

    documents = []
    total_chars = 0
    for document in request.documents:
        text = clean_text(document.text)
        if not text:
            raise HTTPException(status_code=422, detail=f"{document.name}: document is empty.")
        total_chars += len(text)
        documents.append({"name": document.name, "text": text})
    if total_chars > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"Combined input exceeds the {MAX_TEXT_CHARS:,} character limit.")

    source_text = "\n\n".join(document["text"] for document in documents)
    source_sentences = unique_sentences(split_sentences(source_text))
    if not source_sentences:
        raise HTTPException(status_code=422, detail="No readable sentences were found in the input.")
    context_text = "\n".join(source_sentences)
    target_words = SUMMARY_LENGTHS[request.length]
    summaries = {}
    if request.method in {"both", "extractive"}:
        summaries["extractive"] = summarize_extractive(context_text, target_words)
    if request.method in {"both", "abstractive"}:
        try:
            summaries["abstractive"] = summarize_abstractive(context_text, request.model, target_words)
        except (OSError, RuntimeError, ValueError) as error:
            logger.exception("Transformer summarization failed")
            raise HTTPException(
                status_code=503,
                detail=f"Transformer summarization failed. Check model download, memory, and selected model: {error}",
            ) from error

    word_count = len(source_text.split())
    summary_stats = {
        name: {
            "word_count": len(summary.split()),
            "compression_ratio": round((1 - len(summary.split()) / word_count) * 100, 1) if word_count else 0,
        }
        for name, summary in summaries.items()
    }

    evaluation = None
    if request.reference and request.reference.strip():
        evaluation = evaluate_summaries(
            request.reference.strip(),
            summaries,
            include_bertscore=request.include_bertscore,
        )
    elif request.include_bertscore:
        evaluation = {
            "rouge": None,
            "bertscore": {"available": False, "reason": "Provide a reference summary to calculate evaluation metrics."},
        }

    return {
        "documents": [{"name": document["name"], "char_count": len(document["text"])} for document in documents],
        "original_word_count": word_count,
        "summary_stats": summary_stats,
        "summaries": summaries,
        "evaluation": evaluation,
        "model": MODELS[request.model].model_id if "abstractive" in summaries else None,
    }


@app.post("/api/download")
def download(request: DownloadRequest):
    if request.format not in {"txt", "pdf"}:
        raise HTTPException(status_code=422, detail="Format must be txt or pdf.")
    if request.format == "txt":
        stream = BytesIO(request.summary.encode("utf-8"))
        return StreamingResponse(
            stream,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="summary.txt"'},
        )

    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter, title="Generated Summary")
    styles = getSampleStyleSheet()
    content = [Paragraph("Generated Summary", styles["Title"]), Spacer(1, 16)]
    for paragraph in request.summary.splitlines():
        if paragraph.strip():
            content.append(Paragraph(paragraph.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), styles["BodyText"]))
            content.append(Spacer(1, 8))
    document.build(content)
    buffer.seek(0)
    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="summary.pdf"'},
    )
