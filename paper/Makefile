# Build the preprint: make. Package for arXiv: make arxiv.
main.pdf: main.tex references.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

arxiv: main.pdf
	rm -f arxiv.tar.gz
	tar czf arxiv.tar.gz main.tex main.bbl references.bib

clean:
	latexmk -C
	rm -f main.bbl arxiv.tar.gz

.PHONY: arxiv clean
