# Prior-Work Snapshot

- **Snapshot date:** 2026-12-12
- **Repository baseline:** https://github.com/nazly717/spam-transformers-vs-classical, branch `main`, commit `` — initial setup with README.md only.

## Work completed before the sprint
| Asset | Source | Status |
|---|---|---|
| Literature matrix of 11 studies; search log | RMT Assignment 1 | Done (docs/assets/) |
| Content analysis, research gap, RQ1–RQ2, hypotheses H1₁, H1₂ | RMT Assignments 2, 4 | Done (docs/assets/) |
| Dataset choice: SMS Spam Collection, Enron-Spam | RMT Assignment 3 | Done (docs/assets/) |
| Tech stack: Python, scikit-learn, Transformers, Colab GPU, Streamlit | Team decision | Done |

## Not done yet (sprint work)
Deduplication and seeded splits, model training, DistilBERT fine-tuning, significance tests, latency measurement, demo.

## Initial risks
| Risk | Mitigation |
|---|---|
| Colab GPU time limits interrupt DistilBERT | Checkpoint every epoch |
| Exam period reduces availability | Small tickets, WIP limit 2 |
| Results differ by seed or library version | Pinned requirements, logged seeds |
| Only two members | Every PR still needs the other's review |
