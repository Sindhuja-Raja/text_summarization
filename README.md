# Context-Aware Multi-Document Summarizer

A local-first NLP application for PDF/TXT extraction, multi-document synthesis, source-grounded extractive summaries, transformer-based abstractive summaries, reference-based evaluation, and TXT/PDF downloads.

## Architecture

- **React + Vite frontend** (`frontend/`): document upload and text input, extracted-text review, model/method/length controls, comparison cards, evaluation display, and downloads.
- **FastAPI backend** (`backend/app/main.py`): JSON API for extraction, summarization, and export. No database is required; source content stays in the user-controlled local backend.
- **Document layer** (`documents.py`): accepts multiple UTF-8 TXT or text-based PDF files through PyMuPDF, rejects empty/unsupported/encrypted files, and enforces size limits. Scanned PDFs need OCR and are explicitly reported as unsupported.
- **Preprocessing layer** (`preprocessing.py`): Unicode cleanup, sentence segmentation, tokenization, optional NLTK WordNet lemmatization, stopword removal for ranking, and duplicate-sentence removal.
- **Extractive layer** (`extractive.py`): combines TF-IDF sentence salience and TextRank graph centrality; selected source sentences are returned in their original order.
- **Abstractive layer** (`transformer.py`): loads Hugging Face sequence-to-sequence models lazily, chunks by model tokenizer with overlap, summarizes each chunk, then hierarchically consolidates the partial summaries.
- **Evaluation layer** (`evaluation.py`): calculates ROUGE-1/2/L precision, recall, and F1 only when a human reference is supplied. Optional BERTScore requires its separate dependency and model download.

## Model selection

The default is `sshleifer/distilbart-cnn-12-6` (DistilBART): a practical quality/latency compromise for English news/report-style content. It is smaller than full BART, while retaining a summarization-specific checkpoint. Alternatives are `t5-small` for lower resource use and `google/pegasus-xsum` for concise, news-style output. These models are selectable in the interface; weights download from Hugging Face on first abstractive use and are cached locally. CPU inference works but can be slow; a compatible CUDA-enabled PyTorch install is recommended when available. Model output is generative and cannot be guaranteed hallucination-free; compare it with the original documents and use the extractive view to inspect source wording.

## Dataset and evaluation strategy

No sample corpus or fabricated reference summaries are bundled. For experiments, use a permitted multi-document corpus with document clusters and human-written reference summaries (for example, Multi-News, subject to its dataset license and terms). Keep clusters—not individual articles—in train/test splits to prevent information leakage. Report ROUGE-1/2/L F1 against references, alongside compression ratio and human review for factual consistency, entity retention, redundancy, and cross-document coverage. ROUGE and BERTScore are similarity measures, not factuality guarantees. A reference is optional for routine summarization; metric values are omitted unless the user supplies one.

## Folder structure

```text
backend/
  app/
    config.py
    documents.py
    evaluation.py
    extractive.py
    main.py
    preprocessing.py
    transformer.py
  tests/
  requirements.txt
  requirements-bertscore.txt
  pytest.ini
frontend/
  src/
    App.jsx
    main.jsx
    styles.css
  index.html
  package.json
```

## Requirements and installation

- Python 3.10+ and pip
- Node.js 18+ and npm
- Internet access for the first download of selected Hugging Face weights (extractive method does not need model weights)
- Optional: CUDA-enabled PyTorch and compatible NVIDIA drivers for faster inference

### Backend (PowerShell)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
uvicorn app.main:app --reload
```

The API is available at `http://localhost:8000`; interactive API documentation is at `http://localhost:8000/docs`. To enable BERTScore, install `pip install -r requirements-bertscore.txt`; the first evaluation may download an encoder model.

### Frontend (second terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL (normally `http://localhost:5173`). Set `VITE_API_URL` before `npm run dev` if the backend is hosted elsewhere.

### Tests and production build

```powershell
cd backend
pytest
cd ..\frontend
npm run build
```

## Limits and workflow

Uploads accept up to 10 files, each up to 20 MB; combined extracted or pasted input is capped at 200,000 characters. These limits can be adjusted with `MAX_FILES`, `MAX_FILE_BYTES`, and `MAX_TEXT_CHARS`. Chunk sizes respect each model's input window and include overlap before hierarchical consolidation to reduce boundary losses. The interface displays extracted text, source and summary word counts, compression, method distinction, and evaluation caveats. Use the TXT/PDF controls on either summary card to export its content.

Evaluation metrics require a reference summary. BERTScore is opt-in because it has additional dependencies and model weights. Text extraction does not perform OCR on scanned PDFs.
