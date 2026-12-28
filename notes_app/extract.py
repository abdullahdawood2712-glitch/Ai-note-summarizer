"""Text extraction and cleaning for PDF, DOCX, TXT and pasted text."""
import io
import re
import zipfile
from collections import Counter

MAX_CHARS = 300_000
MAX_PAGES = 300
MIN_WORDS = 20
MAX_DOCX_UNZIPPED = 50 * 1024 * 1024
ALLOWED = {"pdf", "docx", "txt"}


class ExtractionError(ValueError):
    """A problem with the input that is safe to show to the user."""


def is_heading(line):
    line = line.strip()
    words = line.split()
    if not words or len(line) > 70 or len(words) > 9 or line[-1] in ".!?,;":
        return False
    if re.match(r"^(\d+(\.\d+)*[.)]?|[IVX]+\.|Chapter \d+|Lecture \d+)\s+[A-Z]", line):
        return True
    if line.isupper() and len(line) > 3:
        return True
    long_words = [w for w in words if len(w) > 3]
    return words[0][0].isupper() and all(w[0].isupper() for w in long_words)


def _strip_page_furniture(pages):
    """Drop page numbers and headers/footers repeated on at least half the pages."""
    split = [[l.strip() for l in p.splitlines() if l.strip()] for p in pages]
    edges = Counter()
    for lines in split:
        edges.update({re.sub(r"\d+", "#", l) for l in lines[:2] + lines[-2:]})
    repeated = {k for k, n in edges.items() if len(split) >= 3 and n >= max(3, len(split) / 2)}
    cleaned = []
    for lines in split:
        keep = []
        for i, line in enumerate(lines):
            at_edge = i < 2 or i >= len(lines) - 2
            if at_edge and re.sub(r"\d+", "#", line) in repeated:
                continue
            if at_edge and re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", line, re.I):
                continue
            keep.append(line)
        cleaned.append("\n".join(keep))
    return cleaned


def clean_text(text):
    """Return paragraphs separated by blank lines, with headings kept on their own."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)  # words split across lines
    lines = [re.sub(r"[ \t\u00a0]+", " ", l).strip() for l in text.split("\n")]
    width = max((len(l) for l in lines), default=0)
    paragraphs, current = [], []

    def flush():
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    for line in lines:
        if not line:
            flush()
        elif re.match(r"^([•▪◦*\-–]|\d+[.)])\s+", line) and not is_heading(line):
            flush()
            current.append(line)
        elif is_heading(line) and (not current or current[-1][-1] in ".!?:"):
            flush()
            paragraphs.append(line)
        else:
            current.append(line)
            if line[-1] in ".!?" and len(line) < width * 0.6:
                flush()
    flush()
    return "\n\n".join(paragraphs)


def _from_pdf(data):
    from pypdf import PdfReader

    if not data.startswith(b"%PDF"):
        raise ExtractionError("This file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ExtractionError("This PDF is password-protected. Remove the password first.")
        if len(reader.pages) > MAX_PAGES:
            raise ExtractionError(f"PDF has more than {MAX_PAGES} pages. Split it first.")
        pages = [page.extract_text() or "" for page in reader.pages]
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError("The PDF is damaged and could not be read.") from exc
    if not "".join(pages).strip():
        raise ExtractionError("No text found. Scanned or image-only PDFs need OCR, which is not supported.")
    return "\n".join(_strip_page_furniture(pages))


def _from_docx(data):
    from docx import Document
    from docx.table import Table

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(i.file_size for i in archive.infolist()) > MAX_DOCX_UNZIPPED:
                raise ExtractionError("This DOCX expands to an unsafe size.")
        document = Document(io.BytesIO(data))
        parts = []
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                for row in block.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells) + ".")
            else:
                parts.append(block.text)
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError("This file is not a valid DOCX document.") from exc
    return "\n\n".join(parts)


def _from_txt(data):
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ["utf-16"]
    elif b"\x00" in data:
        raise ExtractionError("This looks like a binary file, not plain text.")
    else:
        encodings = ["utf-8-sig", "cp1252"]
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ExtractionError("Could not decode the text file. Save it as UTF-8.")


def validate(text):
    if not text.strip():
        raise ExtractionError("The document is empty.")
    if len(text.split()) < MIN_WORDS:
        raise ExtractionError(f"Too little text to summarize (at least {MIN_WORDS} words needed).")
    if len(text) > MAX_CHARS:
        raise ExtractionError(f"Document is too long (limit {MAX_CHARS:,} characters). Split it first.")
    return text


def extract_file(filename, data):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED:
        raise ExtractionError("Unsupported format. Upload a PDF, DOCX or TXT file.")
    if not data:
        raise ExtractionError("The file is empty.")
    reader = {"pdf": _from_pdf, "docx": _from_docx, "txt": _from_txt}[ext]
    return validate(clean_text(reader(data)))


def extract_pasted(text):
    return validate(clean_text(text or ""))
