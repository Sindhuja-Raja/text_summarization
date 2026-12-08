from io import BytesIO

import fitz
from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.preprocessing import clean_text, split_sentences, unique_sentences
from app.extractive import summarize_extractive

client = TestClient(app)


def test_text_cleaning_and_sentence_deduplication():
    assert clean_text("  Alpha\r\n\r\n\r\nBeta  ") == "Alpha\n\nBeta"
    sentences = split_sentences("First sentence. Second sentence!")
    assert sentences == ["First sentence.", "Second sentence!"]
    assert unique_sentences(["Same sentence.", "same sentence!"]) == ["Same sentence."]


def test_extractive_summary_returns_source_sentences_within_budget():
    source = (
        "Climate research tracks long-term temperature trends across the planet. "
        "Scientists use satellite observations and ground measurements. "
        "The combined records reveal changes in atmospheric conditions. "
        "Policy teams use the evidence to plan climate adaptation."
    )
    summary = summarize_extractive(source, target_words=18)
    source_sentences = split_sentences(source)
    assert summary
    assert all(sentence in source_sentences for sentence in split_sentences(summary))
    assert len(summary.split()) <= 18


def test_health_endpoint_lists_transformer_choices():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert set(response.json()["models"]) == {"distilbart", "t5", "pegasus"}


def test_invalid_summary_method_is_rejected_without_loading_a_model():
    response = client.post(
        "/api/summarize",
        json={"documents": [{"text": "A valid document sentence."}], "method": "unknown"},
    )
    assert response.status_code == 422


def test_extract_endpoint_reads_text_and_pdf_uploads():
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "A PDF document contains readable source text.")
    pdf_bytes = pdf.tobytes()
    pdf.close()

    response = client.post(
        "/api/extract",
        files=[
            ("files", ("notes.txt", b"Text document has readable content.", "text/plain")),
            ("files", ("report.pdf", BytesIO(pdf_bytes), "application/pdf")),
        ],
    )
    assert response.status_code == 200
    documents = response.json()["documents"]
    assert len(documents) == 2
    assert "Text document" in documents[0]["text"]
    assert "PDF document" in documents[1]["text"]


def test_empty_and_unsupported_uploads_are_rejected():
    empty = client.post(
        "/api/extract",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    unsupported = client.post(
        "/api/extract",
        files=[("files", ("image.png", b"not a text document", "image/png"))],
    )
    assert empty.status_code == 422
    assert unsupported.status_code == 415


def test_extractive_api_returns_comparison_and_reference_metrics():
    response = client.post(
        "/api/summarize",
        json={
            "documents": [
                {
                    "name": "first.txt",
                    "text": (
                        "Coastal cities are preparing for rising sea levels. "
                        "Local planners are updating flood maps and drainage systems."
                    ),
                },
                {
                    "name": "second.txt",
                    "text": (
                        "Coastal cities are preparing for rising sea levels. "
                        "Residents are being included in adaptation planning."
                    ),
                },
            ],
            "method": "extractive",
            "length": "short",
            "reference": "Coastal cities are updating plans for rising sea levels.",
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["original_word_count"] > result["summary_stats"]["extractive"]["word_count"]
    assert "extractive" in result["summaries"]
    assert result["evaluation"]["rouge"]["extractive"]["rouge1"]["f1"] > 0
    assert result["summaries"]["extractive"].count("Coastal cities are preparing for rising sea levels.") == 1


def test_txt_and_pdf_summary_downloads():
    text_response = client.post("/api/download", json={"summary": "A concise summary.", "format": "txt"})
    pdf_response = client.post("/api/download", json={"summary": "A concise summary.", "format": "pdf"})
    assert text_response.status_code == 200
    assert text_response.text == "A concise summary."
    assert pdf_response.status_code == 200
    assert pdf_response.content.startswith(b"%PDF")


def test_abstractive_method_is_connected_to_transformer_service(monkeypatch):
    monkeypatch.setattr(
        main,
        "summarize_abstractive",
        lambda text, model_key, target_words: "Generated summary based on the input.",
    )
    response = client.post(
        "/api/summarize",
        json={
            "documents": [{"text": "First source sentence. Second source sentence."}],
            "method": "abstractive",
            "model": "t5",
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert result["summaries"]["abstractive"] == "Generated summary based on the input."
    assert result["model"] == "t5-small"
