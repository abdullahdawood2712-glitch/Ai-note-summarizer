"""Minimal ROUGE-1, ROUGE-2 and ROUGE-L F1 (lower-cased words, no stemming)."""
import re
from collections import Counter


def _tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def _f1(overlap, n_candidate, n_reference):
    if not overlap:
        return 0.0
    p, r = overlap / n_candidate, overlap / n_reference
    return 2 * p * r / (p + r)


def _ngram(c, r, n):
    cc = Counter(zip(*(c[i:] for i in range(n))))
    rc = Counter(zip(*(r[i:] for i in range(n))))
    return _f1(sum((cc & rc).values()), sum(cc.values()), sum(rc.values()))


def _lcs(a, b):
    row = [0] * (len(b) + 1)
    for x in a:
        diagonal = 0
        for j, y in enumerate(b, 1):
            above = row[j]
            row[j] = diagonal + 1 if x == y else max(above, row[j - 1])
            diagonal = above
    return row[-1]


def scores(candidate, reference):
    c, r = _tokens(candidate), _tokens(reference)
    return {"rouge1": _ngram(c, r, 1), "rouge2": _ngram(c, r, 2),
            "rougeL": _f1(_lcs(c, r), len(c), len(r))}
