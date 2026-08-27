# IJC manuscript build

The canonical manuscript source is `ijc_paper.tex` with bibliography `mybib.bib`.

Typical build with TeX Live:

```bash
pdflatex ijc_paper.tex
biber ijc_paper
pdflatex ijc_paper.tex
pdflatex ijc_paper.tex
```

The repository also carries `ijc_paper.bbl` for environments where the bibliography backend is unavailable. The IJC class/template files, figures, author photos, and `bullet.png` required by the class are included in this directory.
