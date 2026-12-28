"""Summarization engines, chunking and key-term extraction.

extractive  : TF-IDF + TextRank. Selects sentences from the source. No download.
transformers: seq2seq model (default DistilBART) with map-reduce over chunks.
"""
import os
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .extract import is_heading

LENGTHS = {
    "short": {"ratio": 0.10, "min": 3, "max": 5, "words": 80},
    "medium": {"ratio": 0.20, "min": 5, "max": 10, "words": 180},
    "long": {"ratio": 0.30, "min": 8, "max": 18, "words": 350},
}
STYLES = ("bullets", "headings", "paragraph")
DEFAULT_MODEL = "sshleifer/distilbart-cnn-12-6"
_ABBREVIATIONS = r"\b(e\.g|i\.e|etc|vs|Dr|Mr|Mrs|Ms|Prof|Fig|Eq|al|No|approx)\."


class EngineUnavailable(RuntimeError):
    pass


def split_sentences(paragraph):
    protected = re.sub(_ABBREVIATIONS, lambda m: m.group(1) + "\x01", paragraph)
    parts = re.split(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9•])", protected)
    return [p.replace("\x01", ".").strip() for p in parts if p.strip()]


def parse(text):
    """Return [(section_heading, sentence)] in document order."""
    heading, out = "", []
    for paragraph in text.split("\n\n"):
        if is_heading(paragraph):
            heading = paragraph.rstrip(":")
            continue
        for sentence in split_sentences(paragraph):
            sentence = re.sub(r"^([•▪◦*\-–]|\d+[.)])\s+", "", sentence)
            if len(sentence.split()) >= 4:
                out.append((heading, sentence))
    return out


def chunk_units(units, limit, size=lambda s: len(s.split())):
    """Group sentences into chunks of at most `limit`; split oversized sentences."""
    chunks, current, used = [], [], 0
    for unit in units:
        pieces = [unit]
        if size(unit) > limit:
            words = unit.split()
            step = max(1, int(len(words) * limit / size(unit) * 0.9))
            pieces = [" ".join(words[i:i + step]) for i in range(0, len(words), step)]
        for piece in pieces:
            n = size(piece)
            if current and used + n > limit:
                chunks.append(current)
                current, used = [], 0
            current.append(piece)
            used += n
    if current:
        chunks.append(current)
    return chunks


def rank(sentences):
    """TextRank score per sentence."""
    if len(sentences) < 2:
        return np.ones(len(sentences))
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    except ValueError:  # nothing but stop words or symbols
        return np.ones(len(sentences))
    sim = (matrix @ matrix.T).toarray()
    np.fill_diagonal(sim, 0)
    totals = sim.sum(axis=1, keepdims=True)
    n = len(sentences)
    transition = np.divide(sim, totals, out=np.full_like(sim, 1 / n), where=totals > 0)
    scores = np.full(n, 1 / n)
    for _ in range(50):
        scores = 0.15 / n + 0.85 * transition.T @ scores
    return scores


def _top(sentences, indices, k):
    """Best k of `indices`, skipping near-duplicates. Returned in rank order."""
    scores = rank([sentences[i] for i in indices])
    chosen, seen = [], []
    for j in np.argsort(-scores, kind="stable"):
        words = set(re.findall(r"\w+", sentences[indices[j]].lower()))
        if any(len(words & s) / max(1, len(words | s)) > 0.7 for s in seen):
            continue
        chosen.append(indices[j])
        seen.append(words)
        if len(chosen) == k:
            break
    return chosen


def _shortlist(sentences, limit=2500):
    """Long documents: keep the best sentences of each chunk, then rank those."""
    indices = list(range(len(sentences)))
    total = sum(len(s.split()) for s in sentences)
    if total <= limit:
        return indices, 1
    groups, start = chunk_units(sentences, 900), 0
    keep = []
    per_group = max(3, 200 // len(groups))
    for group in groups:
        # chunk_units may split one huge sentence, so clamp to the real range
        ids = indices[start:start + len(group)]
        start += len(group)
        if ids:
            keep += _top(sentences, ids, per_group)
    return sorted(keep), len(groups)


def key_terms(text, k=10):
    sentences = [s for _, s in parse(text)] or [text]
    vectorizer = TfidfVectorizer(
        stop_words=list(ENGLISH_STOP_WORDS | {"place", "takes", "used", "uses", "using"}), ngram_range=(1, 2),
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z\-]{2,}\b")
    try:
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return []
    names = vectorizer.get_feature_names_out()
    scores = np.asarray(matrix.sum(axis=0)).ravel()
    counts = np.asarray((matrix > 0).sum(axis=0)).ravel()
    # reward phrases that recur
    scores = scores * np.where([" " in n for n in names], np.where(counts > 1, 1.5, 0.3), 1.0)
    terms = []
    for i in np.argsort(-scores, kind="stable"):
        words = set(names[i].split())
        if not any(words & set(t.split()) for t in terms):
            terms.append(str(names[i]))
        if len(terms) == k:
            break
    return terms


def _sections(items, style):
    """items: [(heading, sentence)] in document order."""
    if style == "paragraph":
        return [{"heading": "Summary", "bullets": [" ".join(s for _, s in items)]}]
    if style == "bullets":
        return [{"heading": "Summary", "bullets": [s for _, s in items]}]
    if any(h for h, _ in items):
        sections = []
        for heading, sentence in items:
            heading = heading or "Overview"
            if not sections or sections[-1]["heading"] != heading:
                sections.append({"heading": heading, "bullets": []})
            sections[-1]["bullets"].append(sentence)
        return sections
    third = max(1, -(-len(items) // 3))
    names = ["Opening", "Middle", "Closing"]
    return [{"heading": names[i // third], "bullets": [s for _, s in items[i:i + third]]}
            for i in range(0, len(items), third)]


def _extractive(parsed, length, style):
    sentences = [s for _, s in parsed]
    cfg = LENGTHS[length]
    k = min(cfg["max"], max(cfg["min"], round(len(sentences) * cfg["ratio"])))
    candidates, n_chunks = _shortlist(sentences)
    ranked = _top(sentences, candidates, k)
    items = [parsed[i] for i in sorted(ranked)]
    return _sections(items, style), [sentences[i] for i in ranked[:5]], n_chunks


class HFModel:
    """Thin wrapper over a Hugging Face seq2seq model."""
    limit = 900  # input tokens per chunk

    def __init__(self, name):
        try:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(name)
        except Exception as exc:
            raise EngineUnavailable(
                "The AI model is not available. Install requirements-ai.txt and allow the "
                "first-run download, or choose the extractive engine.") from exc
        self.name = name

    def count(self, text):
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def generate(self, text, max_tokens):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        output = self.model.generate(
            **inputs, max_new_tokens=max_tokens, min_new_tokens=min(30, max_tokens // 3),
            num_beams=4, no_repeat_ngram_size=3, do_sample=False)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


_models = {}


def load_model():
    name = os.environ.get("SUMMARY_MODEL", DEFAULT_MODEL)
    if name not in _models:
        _models[name] = HFModel(name)
    return _models[name]


def map_reduce(sentences, model, target_words):
    """Summarize chunks, then re-summarize until the result is near the target length."""
    units, rounds, n_chunks = sentences, 0, 0
    while True:
        chunks = [" ".join(c) for c in chunk_units(units, model.limit, model.count)]
        n_chunks = n_chunks or len(chunks)
        budget = int(target_words * 1.4)
        per_chunk = max(60, min(200, budget // len(chunks))) if len(chunks) > 1 else min(400, budget)
        outputs = [model.generate(c, min(per_chunk, max(20, model.count(c) // 2))) for c in chunks]
        units = [s for o in outputs for s in split_sentences(o)]
        rounds += 1
        words = sum(len(u.split()) for u in units)
        if len(chunks) == 1 or words <= target_words * 1.3 or rounds == 3:
            return units, n_chunks


def unsupported_numbers(summary, source):
    pattern = r"\d+(?:[.,]\d+)*"
    return sorted(set(re.findall(pattern, summary)) - set(re.findall(pattern, source)))


def summarize(text, length="medium", style="bullets", engine="extractive", model=None):
    if length not in LENGTHS or style not in STYLES or engine not in ("extractive", "transformers"):
        raise ValueError("Invalid length, style or engine.")
    parsed = parse(text)
    if not parsed:
        raise ValueError("No complete sentences found to summarize.")
    sections, points, n_chunks = _extractive(parsed, length, style)
    warnings = []
    if engine == "transformers":
        model = model or load_model()
        output, n_chunks = map_reduce([s for _, s in parsed], model, LENGTHS[length]["words"])
        sections = _sections([("", s) for s in output], style)
        extra = unsupported_numbers(" ".join(output), text)
        if extra:
            warnings.append("Numbers not found in the source, check them: " + ", ".join(extra))
    if n_chunks > 1:
        warnings.append(f"Long document: processed in {n_chunks} chunks and combined.")
    return {
        "sections": sections, "key_points": points, "key_terms": key_terms(text),
        "engine": engine, "length": length, "style": style, "warnings": warnings,
    }
