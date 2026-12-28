# The preprint and its numbers.
#
#   make            main.pdf (needs TeX Live with acmart)
#   make figures    redraw figures/ from analysis/results/ (needs uv; no photos)
#   make summary    print every number the paper quotes, from analysis/results/ (needs uv; no photos)
#   make arxiv      arxiv.tar.gz: sources, figures and .bbl
#   make anon       anonymous.pdf: the double-blind review version (no authors, code link or acknowledgements)
#
# The analyses that fill analysis/results/ need the photos. README.md lists them in order.
main.pdf: main.tex references.bib figures/strangers.pdf figures/lineups.pdf
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

figures figures/strangers.pdf figures/lineups.pdf: analysis/figures.py analysis/results/strangers_all.csv analysis/results/intervals.csv
	uv run --group paper analysis/figures.py

summary:
	uv run --group paper analysis/summary.py

arxiv: main.pdf
	rm -f arxiv.tar.gz
	tar czf arxiv.tar.gz main.tex main.bbl references.bib figures/strangers.pdf figures/lineups.pdf

anon: main.tex references.bib figures/strangers.pdf figures/lineups.pdf
	sed 's/\\documentclass\[sigconf,nonacm\]{acmart}/\\documentclass[sigconf,review,anonymous]{acmart}/' main.tex > anonymous.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error anonymous.tex
	rm -f anonymous.tex

clean:
	latexmk -C
	rm -f main.bbl arxiv.tar.gz anonymous.*

.PHONY: figures summary arxiv anon clean
