# main.tex -> Word (MME)
1. Compile main.tex (pdflatex, bibtex, pdflatex x2) so main.aux and main.bbl are current.
2. `python3 tex2word.py <latex_MME> <work>`; put Fig1–6 PNG at 600 dpi in `<work>/figs/` (Fig3: `pdftoppm -r 600 -png -singlefile figures/Fig3.pdf figs/Fig3`).
3. `pandoc <work>/word_src.tex -s -f latex -t markdown-raw_tex --wrap=none -o <work>/word_src.md`
4. `python3 build_docx.py <work> manuscript_MME.docx`
Numbering of sections, equations, tables, figures and citations is taken from main.aux, so it matches the PDF.
