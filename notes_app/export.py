"""Export a summary to TXT, DOCX or PDF."""
import io
import os
import re
from xml.sax.saxutils import escape

NOTICE = ("Automatically generated. It may omit or misrepresent information. "
          "Check important facts against the original document.")


def _blocks(title, result):
    yield "title", title
    yield "note", f"Engine: {result['engine']} | Length: {result['length']} | {NOTICE}"
    for section in result["sections"]:
        yield "heading", section["heading"]
        for bullet in section["bullets"]:
            yield ("text" if result["style"] == "paragraph" else "bullet"), bullet
    yield "heading", "Key points"
    for point in result["key_points"]:
        yield "bullet", point
    yield "heading", "Key terms"
    yield "text", ", ".join(result["key_terms"]) or "None found"


def to_txt(title, result):
    fmt = {"title": "{}\n", "note": "{}\n", "heading": "\n{}\n", "bullet": "- {}\n", "text": "{}\n"}
    return "".join(fmt[kind].format(text) for kind, text in _blocks(title, result)).encode("utf-8")


def to_docx(title, result):
    from docx import Document

    document = Document()
    for kind, text in _blocks(title, result):
        text = re.sub(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd]", "", text)
        if kind == "title":
            document.add_heading(text, 0)
        elif kind == "heading":
            document.add_heading(text, 1)
        elif kind == "bullet":
            document.add_paragraph(text, style="List Bullet")
        else:
            document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _pdf_font():
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf",
                 "/Library/Fonts/Arial Unicode.ttf"):
        if os.path.exists(path):
            pdfmetrics.registerFont(TTFont("Body", path))
            return "Body"
    return "Helvetica"


def to_pdf(title, result):
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    font = _pdf_font()
    styles = getSampleStyleSheet()
    for name in ("Title", "Heading2", "BodyText", "Italic", "Bullet"):
        styles[name].fontName = font
    mapping = {"title": "Title", "note": "Italic", "heading": "Heading2",
               "bullet": "Bullet", "text": "BodyText"}
    story = [Paragraph(escape(text), styles[mapping[kind]],
                       bulletText="•" if kind == "bullet" else None)
             for kind, text in _blocks(title, result)]
    buffer = io.BytesIO()
    SimpleDocTemplate(buffer, title=title).build(story)
    return buffer.getvalue()


FORMATS = {
    "txt": (to_txt, "text/plain; charset=utf-8"),
    "docx": (to_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    "pdf": (to_pdf, "application/pdf"),
}
