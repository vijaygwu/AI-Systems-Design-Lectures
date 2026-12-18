# Plan: fact-check the notes and fill the notebook gaps

Date: 2026-12-18. Branch: `review-and-notebooks`.

## Goal

Raise the repo from about 8.2/10 by:

1. Fact-checking all ten lecture notes against sources, starting with the Week 8 figures that came from memory (the Grubhub and Netflix interleaving figures).
2. Adding notebooks for the five lectures that have none: 1, 2, 8, 9 and 10.

## Work split (parallel agents)

| Agent | Scope | Output |
|---|---|---|
| review-A | notes 01–05 | fixes in place, and a log of every checked claim with its source |
| review-B | notes 06–10 (Week 8 first) | fixes in place, plus the same kind of log |
| nb-A | notebooks 01 and 02 | executed `.ipynb` files |
| nb-B | notebooks 08 and 09 | executed `.ipynb` files |
| nb-C | notebook 10 | executed `.ipynb` file |

## Notebook conventions (same as 03–07)

- Cell 1 is a title and an intro. Cell 2 is the Colab badge.
- Only numpy, scipy, pandas, scikit-learn and matplotlib, using synthetic data.
- Executed in place, with no errors or stderr.
- Every number in the markdown matches the outputs.
- No local paths. Metadata holds only `kernelspec` and `language_info`.
- Each runs in under 2 minutes in CI.

## Integration (me)

- Add the new notebooks to the CI matrix, the README tables, the badges ("Notebooks-10") and the repo tree.
- Link each note to its notebook.
- Change the banners to "Fact-checked against sources; not yet reviewed by the instructor". The instructor review still belongs to the author.
- Re-run everything, open a PR and confirm CI passes.
