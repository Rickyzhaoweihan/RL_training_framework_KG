# Makefile for PanKLLM KDD Paper
# Usage: make [target]

MAIN = sample-sigconf
LATEX = pdflatex
BIBTEX = bibtex

# Default target
all: $(MAIN).pdf

# Build PDF
$(MAIN).pdf: $(MAIN).tex references.bib
	$(LATEX) $(MAIN)
	$(BIBTEX) $(MAIN)
	$(LATEX) $(MAIN)
	$(LATEX) $(MAIN)

# Quick build (no bibliography)
quick:
	$(LATEX) $(MAIN)

# Clean auxiliary files
clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out
	rm -f $(MAIN).toc $(MAIN).lof $(MAIN).lot $(MAIN).fls $(MAIN).fdb_latexmk
	rm -f $(MAIN).synctex.gz

# Clean everything including PDF
cleanall: clean
	rm -f $(MAIN).pdf

# Word count (approximate)
count:
	@texcount -inc -incbib $(MAIN).tex | grep "Words in text"

# Check for common issues
check:
	@echo "Checking for common issues..."
	@grep -n "TODO" $(MAIN).tex || echo "No TODOs found"
	@grep -n "PLACEHOLDER" $(MAIN).tex || echo "No PLACEHOLDERs found"
	@grep -n "\\\\cite{}" $(MAIN).tex || echo "No empty citations found"

# Watch for changes and rebuild (requires fswatch or inotifywait)
watch:
	@echo "Watching for changes..."
	@while true; do \
		inotifywait -q -e modify $(MAIN).tex references.bib; \
		make quick; \
	done

.PHONY: all quick clean cleanall count check watch

