# Requires GNU Make, Pandoc, and pdfLaTeX with TikZ.
# make docs: compile design Markdown to build/design/, preserving source paths.
# make list-docs: list PDFs; make clean-docs: remove generated design output.
# Individual PDFs can be built directly, e.g. make build/design/system.pdf.

.DEFAULT_GOAL := docs
.DELETE_ON_ERROR:

PANDOC ?= pandoc
PDF_ENGINE ?= pdflatex
DOC_SOURCES := $(shell find design -type f -name '*.md' ! -name 'README.md' | LC_ALL=C sort)
DOC_PDFS := $(patsubst %.md,build/%.pdf,$(DOC_SOURCES))
DOC_FLAGS := --from=markdown+tex_math_dollars+raw_tex --standalone --toc --toc-depth=2 --number-sections
DOC_FLAGS += --pdf-engine=$(PDF_ENGINE) --pdf-engine-opt=-no-shell-escape
DOC_FLAGS += -V geometry:margin=25mm -V fontsize=11pt

.PHONY: docs list-docs clean-docs
docs: $(DOC_PDFS)

list-docs:
	@$(foreach pdf,$(DOC_PDFS),printf '%s\n' '$(pdf)';)

build/design/references.pdf: DOC_FLAGS += --citeproc
build/design/references.pdf: design/references.bib

build/%.pdf: %.md Makefile
	@mkdir -p '$(@D)'
	$(PANDOC) $(DOC_FLAGS) '$<' --output='$@' > '$(@D)/$(*F).log' 2>&1 || { cat '$(@D)/$(*F).log'; exit 1; }

clean-docs:
	rm -rf -- build/design
