import io
import json
import re
import zipfile
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

from notes_app.app import create_app
from notes_app.export import FORMATS
from notes_app.extract import ExtractionError, clean_text, extract_file, extract_pasted
from notes_app.rouge import scores
from notes_app.summarize import chunk_units, map_reduce, parse, summarize, unsupported_numbers

SAMPLE = (Path(__file__).parent.parent / "data/sample/photosynthesis_notes.txt").read_text()


def make_pdf(pages):
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for number, lines in enumerate(pages, 1):
        for i, line in enumerate(["Biology 101 Lecture"] + lines + [f"Page {number}"]):
            pdf.drawString(50, 800 - 20 * i, line)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def long_text(n=600):
    return "\n\n".join(f"Experiment {i} measured the reaction rate of enzyme sample {i % 17} "
                       f"under condition {i % 5} in the laboratory." for i in range(n))


# ---- extraction ----
def test_pdf_removes_headers_and_page_numbers():
    pages = [[f"Topic {w} is explained in this sentence about cells and their many functions."]
             for w in ("alpha", "beta", "gamma", "delta")]
    text = extract_file("a.pdf", make_pdf(pages))
    assert "alpha" in text and "delta" in text
    assert "Biology 101" not in text and "Page 2" not in text


def test_docx_with_table():
    document = Document()
    document.add_heading("Cells", 1)
    document.add_paragraph("The cell is the basic unit of life and " * 4)
    document.add_table(rows=1, cols=2).rows[0].cells[0].text = "Mitochondria"
    buffer = io.BytesIO()
    document.save(buffer)
    text = extract_file("a.DOCX", buffer.getvalue())
    assert "basic unit" in text and "Mitochondria" in text


def test_whitespace_and_hyphenation():
    assert clean_text("photo-\nsynthesis   is\t\tgreat") == "photosynthesis is great"


@pytest.mark.parametrize("name,data", [
    ("a.exe", b"x" * 100), ("noextension", b"words " * 50), ("a.txt", b""),
    ("a.txt", b"   \n  "), ("a.txt", b"too short"), ("a.txt", b"\x00\x01" * 100),
    ("a.pdf", b"not a pdf at all"), ("a.pdf", b"%PDF-1.4 broken"), ("a.docx", b"not a zip"),
])
def test_bad_files(name, data):
    with pytest.raises(ExtractionError):
        extract_file(name, data)


def test_blank_and_encrypted_pdf():
    for password in (None, "secret"):
        writer = PdfWriter()
        writer.add_blank_page(200, 200)
        if password:
            writer.encrypt(password, algorithm="RC4-128")
        buffer = io.BytesIO()
        writer.write(buffer)
        with pytest.raises(ExtractionError):
            extract_file("a.pdf", buffer.getvalue())


def test_too_long():
    with pytest.raises(ExtractionError):
        extract_pasted("word " * 70_000)


# ---- summarization ----
def test_lengths_and_no_invented_sentences():
    text = extract_pasted(SAMPLE)
    source = {s for _, s in parse(text)}
    sizes = []
    for length in ("short", "medium", "long"):
        result = summarize(text, length)
        bullets = result["sections"][0]["bullets"]
        assert set(bullets) <= source
        sizes.append(len(bullets))
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    assert result["key_terms"]


def test_heading_style_uses_document_headings():
    result = summarize(extract_pasted(SAMPLE), "long", "headings")
    assert "Calvin Cycle" in [s["heading"] for s in result["sections"]]


def test_long_document_is_chunked():
    result = summarize(extract_pasted(long_text()), "medium")
    assert any("chunks" in w for w in result["warnings"])


def test_chunk_limit_and_oversized_sentence():
    chunks = chunk_units(["word " * 250, "short one"], 100)
    assert all(sum(len(s.split()) for s in c) <= 100 for c in chunks)


def test_map_reduce_with_fake_model():
    """Checks the chunk/combine logic only, not model quality."""
    class Fake:
        limit, calls = 100, 0
        def count(self, t): return len(t.split())
        def generate(self, t, n):
            self.calls += 1
            return " ".join(t.split()[:10]) + "."
    model = Fake()
    out, n_chunks = map_reduce([s for _, s in parse(long_text(80))], model, 50)
    assert n_chunks > 1 and model.calls > n_chunks
    assert sum(len(s.split()) for s in out) <= 100


def test_number_check():
    assert unsupported_numbers("It rose 45% in 2020", "In 2020 it rose") == ["45"]


def test_rouge():
    assert scores("the cat sat", "the cat sat")["rougeL"] == 1
    assert scores("dog", "cat")["rouge1"] == 0


@pytest.mark.parametrize("fmt", ["txt", "docx", "pdf"])
def test_exports(fmt):
    result = summarize(extract_pasted(SAMPLE))
    data = FORMATS[fmt][0]("Notes <b>&", result)
    if fmt == "txt":
        assert b"Key terms" in data
    elif fmt == "docx":
        assert zipfile.is_zipfile(io.BytesIO(data))
    else:
        assert "Key terms" in PdfReader(io.BytesIO(data)).pages[-1].extract_text() + \
            PdfReader(io.BytesIO(data)).pages[0].extract_text()


# ---- web app ----
@pytest.fixture
def app(tmp_path):
    return create_app({"DATABASE": str(tmp_path / "t.db"), "SECRET_KEY": "test", "TESTING": True})


def token(client):
    client.get("/login")
    with client.session_transaction() as s:
        return s["csrf"]


def register(app, name):
    client = app.test_client()
    client.post("/register", data={"csrf_token": token(client), "username": name,
                                   "password": "password123", "confirm": "password123"})
    client.get("/workspace")
    with client.session_transaction() as s:
        client.csrf = s["csrf"]
    return client


def test_full_flow_and_isolation(app):
    alice, bob = register(app, "alice"), register(app, "bob")
    response = alice.post("/api/summarize", data={"text": SAMPLE, "title": "Bio"},
                          headers={"X-CSRF-Token": alice.csrf})
    assert response.status_code == 200
    doc = response.get_json()["id"]
    assert alice.post(f"/api/documents/{doc}/save", headers={"X-CSRF-Token": alice.csrf}).status_code == 200
    assert b"Bio" in alice.get("/").data and b"Bio" not in bob.get("/").data
    assert alice.get(f"/documents/{doc}").status_code == 200
    for url in (f"/documents/{doc}", f"/documents/{doc}/export/txt"):
        assert bob.get(url).status_code == 404
        assert app.test_client().get(url).status_code == 302
    for url in (f"/api/documents/{doc}/save", f"/documents/{doc}/delete"):
        assert bob.post(url, headers={"X-CSRF-Token": bob.csrf}).status_code == 404
    assert alice.get(f"/documents/{doc}/export/pdf").data.startswith(b"%PDF")


def test_csrf_password_hash_and_logout(app):
    client = register(app, "carol")
    assert client.post("/api/summarize", data={"text": SAMPLE}).status_code == 400
    with app.app_context():
        from notes_app.db import get_db
        stored = get_db().execute("SELECT password_hash FROM users").fetchone()[0]
    assert "password123" not in stored
    client.post("/logout", data={"csrf_token": client.csrf})
    assert client.get("/").status_code == 302


def test_login_rate_limit(app):
    client = app.test_client()
    csrf = token(client)
    codes = [client.post("/login", data={"csrf_token": csrf, "username": "x", "password": "y"}).status_code
             for _ in range(6)]
    assert codes[-1] == 429


def test_api_errors(app):
    client = register(app, "dave")
    headers = {"X-CSRF-Token": client.csrf}
    bad = client.post("/api/summarize", headers=headers,
                      data={"file": (io.BytesIO(b"junk"), "a.zip")})
    assert bad.status_code == 400 and "Unsupported" in bad.get_json()["error"]
    big = client.post("/api/preview", headers=headers,
                      data={"file": (io.BytesIO(b"a" * 11_000_000), "a.txt")})
    assert big.status_code == 413
    option = client.post("/api/summarize", headers=headers, data={"text": SAMPLE, "length": "huge"})
    assert option.status_code == 400
