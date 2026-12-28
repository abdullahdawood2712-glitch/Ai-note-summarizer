# Dataset and document sources

## SciTLDR (main reference set)
| Item | Detail |
|---|---|
| Source | https://huggingface.co/datasets/allenai/scitldr (Allen Institute for AI) |
| Paper | Cachola et al., "TLDR: Extreme Summarization of Scientific Documents", 2020 |
| License | Apache 2.0 according to the card's licensing section; the page header shows "unknown". State both. |
| Size | About 5.4K TLDRs over 3.2K papers (train 1,992 papers; validation and test about 620 each) |
| Config used | AIC (abstract, introduction, conclusion) |
| Text field | `source` (list of sentences) |
| Summary field | `target` (one or more one-sentence TLDRs) |
| Other fields | `paper_id`, `title`, `source_labels`, `rouge_scores` |

**Subset:** 100 papers sampled from the test split with random seed 42
(`python -m scripts.prepare_scitldr`). The test split has several references per paper,
and 100 papers are small enough to run on a CPU. The app is not trained on this data.

**Is it a suitable target?** Only partly. A TLDR is about 20 words in one sentence, while
students need several structured points. So the evaluation compares a single sentence
(the top-ranked one, or the model's short summary) with each reference and keeps the best
score. This measures whether the main contribution is found. It does not measure coverage,
so it is paired with the human checklist.

The arXiv summarization set was not chosen: it is much larger and needs more storage.

## Own lecture notes (to be completed by the student)
Add 5-10 documents you have permission to use to `data/my_eval/notes.jsonl`, one per line:

    {"id": "lecture1", "text": "...", "references": ["summary written by a person"]}

References must be written by a person before looking at the system output.
Record for each: where it came from, permission or license, and who wrote the reference.

`data/sample/photosynthesis_notes.txt` is an AI-written demo and test file.
It is **not** evaluation data and has no reference summary.
