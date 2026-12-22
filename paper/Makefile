.PHONY: all figures pdf clean

all: figures pdf

figures:
	python3 make_figures.py

pdf:
	tectonic nyx.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out
