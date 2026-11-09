# Camera-ready paper

Camera-ready version of the CODS 2026 paper, as LaTeX source in the ACM `acmart` format
(sigconf), with the compiled PDF `manuscript_v2.pdf`.

## Build

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`acmart.cls` (v2.21) and `ACM-Reference-Format.bst` are included, so the source builds the same
everywhere. On Overleaf, upload the folder, choose pdfLaTeX and set the main document to
`main.tex`.

## Figures

* Figure 1: `figures/fig1_architecture_v2.pdf`. Its editable source is
  `figures/fig1_architecture_v2.drawio` (open it in draw.io or diagrams.net).
* Figure 2: drawn with PGFPlots in `figures/fig2_protocol.tex`.

## Still to complete before the final upload

* The ACM rights block (DOI, ISBN) holds placeholders.
* Two author e-mail addresses are still to be added.
* Seven statements are marked with `\confirm{...}` for a final check. Set `\draftmarkstrue` in
  `main.tex` to see them in colour.
