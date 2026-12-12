# Current submission: 12 December 2026

Use only these submission documents:

- [Manuscript](HPPSO_Manuscript.pdf): the latest manuscript, with updated availability statements.
- [Response to Reviewer 2](Response_to_Reviewer_2.pdf) and [editable text](Response_to_Reviewer_2.txt).
- [Graphical abstract](Graphical_Abstract.pdf) and [PNG](Graphical_Abstract.png).
- [LaTeX source](manuscript/manuscript.tex), bibliography and referenced assets.
- [Checksums](SHA256SUMS.txt) and [verification record](provenance/verification.json).

Fixed snapshot: [manuscript-2026-12-12-v2](https://github.com/mohSakka/HPPSO/tree/manuscript-2026-12-12-v2). The selection inventory records the original PDF's modification time and SHA-256. It was the latest manuscript PDF in the workspace, not the latest response or figure PDF. Scientific results and numerical rows were preserved. Code availability and Data availability were updated during consolidation. The follow-up layout correction places Tables 73 and 74 in order on pages 124-125, enlarges their text, keeps function groups together, and marks the continued table explicitly.

## Build the manuscript

From `paper/manuscript/`, with a LaTeX installation containing the packages in the preamble:

```sh
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The compiled file is `manuscript/manuscript.pdf`; copy it to `paper/HPPSO_Manuscript.pdf` after checking. Build intermediates are ignored. The tracked BBL allows a build without regenerating the bibliography. The response PDF is generated from its editable TXT using `scripts/build_response.py` (Python with ReportLab).

## Code and evidence

- Original code: [8aec03f022d5](https://github.com/mohSakka/HPPSO/tree/8aec03f022d5e08893b86c0037d227cdb83cb1d7). See [REPRODUCE_R2.md](../REPRODUCE_R2.md).
- Historical evidence: [19c23958154b](https://github.com/mohSakka/HPPSO/tree/19c23958154bbcee3022df4548f5b1be3c8fe3fe).
- Historical evidence plus the 400-run mutation supplement: [r2-final-2026-12-11-v2](https://github.com/mohSakka/HPPSO/releases/tag/r2-final-2026-12-11-v2). Its content and checksums are unchanged.
- December 12 global inertia sensitivity: [input, script and results](manuscript/inertia_sensitivity/). Run `python paper/manuscript/inertia_sensitivity/analyze_global80.py` from the repository root; it reproduces the global Holm correction using Python's standard library. It does not rerun optimizers.

Paths beginning `HPPSO-main/` or `manuscript_r2/` in historical reproduction statements refer to the extracted historical evidence ZIP, not the cleaned checkout. The 16-dataset transfer analysis is post hoc. Historical tuning independence and canonical T20 intent remain unresolved. No new optimization experiments were run during consolidation.

## Version policy

This directory is the only current submission. Older working versions are preserved in one local recovery archive outside the Git checkout and in Git history or the historical release. Do not select a version by a generated file's new timestamp after rebuilding: use this README and the fixed tag.
