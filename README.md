# AI Notes Summarizer
Turns PDF, DOCX, TXT or pasted study material into a structured summary with key points
and key terms. Each user has a private history and can export to PDF, DOCX or TXT.

## Run
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python run.py                      # open http://127.0.0.1:5000

For the AI (abstractive) engine also run `pip install -r requirements-ai.txt`.
The first use downloads `sshleifer/distilbart-cnn-12-6`; override with `SUMMARY_MODEL`.

## How it works
1. **Extract** (`extract.py`): read the file, remove repeated headers and page numbers,
   fix hyphenation and whitespace, reject empty, damaged or unsupported input.
2. **Summarize** (`summarize.py`):
   - *Extractive:* TF-IDF similarity and TextRank choose source sentences.
     Long documents are split into 900-word chunks, shortlisted, then ranked together.
   - *AI:* token-sized chunks are summarized by the model, then combined and summarized again.
3. **Key terms:** highest TF-IDF words and two-word phrases. Key points are the five
   highest-ranked source sentences (extractive, with either engine).
4. **Store and export:** SQLite; every document query is filtered by the logged-in user.

## Security
Hashed passwords (Werkzeug), CSRF tokens, HttpOnly SameSite cookies, login rate limiting,
auto-escaped output, content security policy, upload size limits.
Uploaded files are not kept; extracted text is stored with the summary. Unsaved drafts are
replaced by the next summary.

## Test and evaluate
    python -m pytest -q
    python -m scripts.prepare_scitldr                    # needs requirements-ai.txt
    python -m scripts.evaluate data/scitldr/subset.jsonl --engine lead
    python -m scripts.evaluate data/scitldr/subset.jsonl --engine extractive
    python -m scripts.evaluate data/scitldr/subset.jsonl --engine transformers

**Status:** the automated tests cover extraction, bad files, chunking, exports, login and
user isolation. The AI model, the SciTLDR download and the SciTLDR scores have **not been
run yet**; the chunk-and-combine logic is tested with a stand-in model only.

## Documentation
- [Dataset](docs/dataset.md)
- [Evaluation checklist](docs/evaluation_checklist.md)
- [Limitations](docs/limitations.md)
