"""Score summaries against human references.

python -m scripts.evaluate data/scitldr/subset.jsonl --engine extractive
Input: one JSON object per line: {"id", "text", "references": [..]}.
Writes results/<engine>.csv with per-document ROUGE and the summary for human review.
"""
import argparse
import csv
import json
from pathlib import Path

from notes_app.rouge import scores
from notes_app.summarize import parse, split_sentences, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("--engine", choices=["extractive", "transformers", "lead"], default="extractive")
    args = parser.parse_args()
    rows = []
    with open(args.data, encoding="utf-8") as handle:
        for line in filter(str.strip, handle):
            item = json.loads(line)
            if args.engine == "lead":  # baseline: first sentence of the document
                output = (split_sentences(item["text"]) or [""])[0]
            else:
                result = summarize(item["text"], "short", "bullets", args.engine)
                # SciTLDR references are one sentence, so compare the top-ranked sentence
                if args.engine == "extractive":
                    output = result["key_points"][0]
                else:
                    output = " ".join(b for s in result["sections"] for b in s["bullets"])
            best = [scores(output, ref) for ref in item["references"]]
            row = {"id": item["id"], "source_sentences": len(parse(item["text"])),
                   "summary": output}
            row.update({k: max(b[k] for b in best) for k in best[0]})
            rows.append(row)
    if not rows:
        raise SystemExit("No records found.")
    out = Path("results") / f"{args.engine}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} documents, engine={args.engine}")
    for key in ("rouge1", "rouge2", "rougeL"):
        print(f"  {key} F1: {sum(r[key] for r in rows) / len(rows):.3f}")


if __name__ == "__main__":
    main()
