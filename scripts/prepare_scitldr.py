"""Download a reproducible 100-paper subset of SciTLDR (AIC config, test split).

Needs: pip install -r requirements-ai.txt, and access to huggingface.co.
Run from the project root: python -m scripts.prepare_scitldr
"""
import json
import random
from pathlib import Path

N, SEED = 100, 42
URL = ("hf://datasets/allenai/scitldr@refs%2Fconvert%2Fparquet/AIC/test/*.parquet")


def as_text(value, sep):
    return sep.join(value) if isinstance(value, list) else str(value)


def main():
    from datasets import load_dataset

    data = load_dataset("parquet", data_files={"test": URL}, split="test")
    picked = sorted(random.Random(SEED).sample(range(len(data)), min(N, len(data))))
    out = Path("data/scitldr/subset.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for i in picked:
            row = data[i]
            handle.write(json.dumps({
                "id": row["paper_id"],
                "text": as_text(row["source"], " "),
                "references": row["target"] if isinstance(row["target"], list) else [row["target"]],
            }) + "\n")
    print(f"Wrote {len(picked)} of {len(data)} test papers to {out}")


if __name__ == "__main__":
    main()
