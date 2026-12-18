# Plan: AI Systems Design self-study repo

Source: `~/Desktop/AI-Systems-Design` (SEAS 8500 decks for Weeks 1–7, 9 and 10, plus 7 papers).
Model: github.com/vijaygwu/Generative-AI-Lectures and Autonomous-Systems-Lectures.

## Layout

- `slides/` — PDFs exported from the decks, renamed `NN-topic.pdf`. Week 10 is already a PDF.
- `notes/` — Markdown notes for all ten lectures, marked as unreviewed drafts. Week 8
  (continual learning and testing in production, Huyen Ch. 9) has notes but no deck.
- `notebooks/` — five small notebooks (NumPy, pandas, scikit-learn, SciPy, Matplotlib; no GPU).
- `README.md`, `LICENSE.md` (all rights reserved, third-party notice), `requirements.txt`,
  `.gitignore`, `.github/workflows/notebooks.yml`.
- Papers are linked, not redistributed.

## Fixes to the decks (edited in copies; originals untouched)

1. Week 3, reservoir sampling slide: wrong "chance of staying" probabilities.
2. Week 4, agenda slide: copy of Week 3's agenda.
3. Week 9, SLURM example: `--time` comment says "when to start"; it is the run-time limit.
4. Week 2, GPT-3 tokens: 500B is the dataset size; training used 300B.
5. Remove class-logistics slides (SEAS Online welcome, Honorlock check) and the Week 6
   praxis preview, which are for enrolled doctoral students.
6. Week 10 (PDF, not editable): EU AI Act penalties and the status of US policy documents
   are corrected in the notes and in an errata section of the README.

## Work split

- Notes: three parallel agents (Weeks 1–3, 4–6, 7–10). Each also writes check-yourself
  questions with model answers.
- Notebooks: one agent; each notebook must run headless in a clean Python 3.12 env.
- Main thread: deck fixes, PDF export, figure-slide review, README, license, CI, publishing.

## Publishing

New public repo `vijaygwu/AI-Systems-Design-Lectures`, with topics and a description.
