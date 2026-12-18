# Final COMS 4705 report

This directory contains the final 8-page COMS 4705 report, *What Does a Wish Leave
Out? Requirement Recovery in Wish-Driven Code Agents*. The body ends on page 8,
Team contributions begins on page 9, and references run from page 9 through page 11
(11 pages total). There is no appendix. It is distinct from the repository's extended
measured report (`../main.pdf`), which is untouched.

## Build

Run from this directory:

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

The build produces `main.pdf` and the usual LaTeX by-products (`.aux`, `.bbl`,
`.blg`, `.log`, `.out`), which are gitignored and not committed.

## Files

- `main.tex` — report source
- `main.pdf` — compiled 11-page report
- `tables_conditions.tex` — condition results table included by `main.tex`
- `tables_arch.tex` — detector architecture table included by `main.tex`
- `tables_value.tex` — question-value table included by `main.tex`
- `references.bib` — bibliography
- `neurips_2019.sty` — NeurIPS 2019 style file
- `PROVENANCE.md` — where every report number comes from. Paths are relative to the
  distributed report bundle; repository equivalents are mapped in `REPO_REPORT_CROSSWALK.md`.
- `REPO_REPORT_CROSSWALK.md` — report-to-repository verification map, written against
  PR #86; a later PR (#89) changed only the extended `paper/main.tex` and `paper/main.pdf`.

## E5 evidence

The recovered E5 LoRA audit is [`notebooks/e5_lora_audit.ipynb`](../../notebooks/e5_lora_audit.ipynb).
Sections 1–2 recompute the architecture rows and locate the gain offline from embedded
R2b predictions: E5+LoRA flags 7 of 85 error-behaviour requirements against 2 for frozen
E5, with 13 false positives against 0; all of the net macro-F1 gain (+0.029) is error
behaviour; the exploratory paired task bootstrap is [-0.009, +0.066]. Section 3 is an
optional controlled comparison on an A100 (25 fits per arm). The archived E5 LoRA fits
were run locally, not on an A100.

Repository artifacts behind the report are committed under `results/` (including
`results/analysis/arch-study/`, `results/analysis/value-study/` and
`results/analysis/critic-h5/`) and `notebooks/`; the full report bundle (extra run traces,
unit records and provenance) is distributed separately and is not committed here.
