---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools build one site (`docs/README.md` explains the split): mystmd builds the prose from `docs/myst.yml`, and Zensical with mkdocstrings builds the API reference from `mkdocs.yml`, mounted at `/reference/`. `pages.yml` deploys it on every push to `main`. Docstrings are Google style, as `mkdocs.yml` renders them.

## Notebooks

Example notebooks live in `docs/notebooks/` as executed `.ipynb` files: write the source in jupytext percent format, convert and execute it, commit the `.ipynb` with its outputs and delete the `.py`. mystmd renders the committed outputs without running them. Figures render inline with `plt.show()`; don't use `savefig` or commit PNG files. The full standards are in [`.github/instructions/docs-examples.instructions.md`](../../.github/instructions/docs-examples.instructions.md).
