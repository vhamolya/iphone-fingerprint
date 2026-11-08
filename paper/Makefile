# Build the preprint: make. Rebuild the figures from results.py: make figures. Package for arXiv: make arxiv.
main.pdf: main.tex references.bib $(wildcard figures/*.pdf)
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures:
	uv run make_figures.py

arxiv: main.pdf
	rm -f arxiv.tar.gz
	tar czf arxiv.tar.gz main.tex main.bbl references.bib figures/*.pdf

clean:
	latexmk -C
	rm -f main.bbl arxiv.tar.gz

.PHONY: figures arxiv clean
