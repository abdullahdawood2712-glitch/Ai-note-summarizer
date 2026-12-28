# Limitations
- Summaries can omit or misrepresent information. Always check the source.
- Extractive engine: sentences are copied from the source, but selection can drop context,
  leave "this" or "it" without its referent, or miss an important point.
- AI engine: can invent or distort facts. The number check flags only unmatched digits.
  DistilBART was trained on news, not lecture notes.
- English only (stop words and sentence splitting).
- No OCR: scanned PDFs are rejected. Equations, figures and multi-column layouts may extract badly.
- Heading detection is heuristic.
- Limits: 10 MB upload, 300 PDF pages, 300,000 characters.
- PDF export uses a Unicode font if one is found; otherwise non-Latin characters may not render.
- Security: the login rate limit is in memory, there is no password reset, and the database is
  not encrypted. `run.py` is for local use. For deployment use a WSGI server with HTTPS and
  set `SECRET_KEY` and `COOKIE_SECURE=1`.
