"""Writes each example's notebook from its .py file: `# %%` starts a code cell, `# %% [markdown]` a
markdown cell. The .py file is the source; test/python/test_examples.py checks that the two agree.

    python make_notebooks.py
"""
import pathlib

import nbformat

HERE = pathlib.Path(__file__).resolve().parent
EXAMPLES = ("temporal_paths", "cugraph_algorithms", "graphrag", "gnn_sampling")


def notebook_of(source):
    cells = []
    kind, lines = None, []

    def flush():
        text = "\n".join(lines).strip()
        if kind == "markdown":
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif kind == "code" and text:
            cells.append(nbformat.v4.new_code_cell(text))

    for line in source.splitlines():
        if line.startswith("# %% [markdown]"):
            flush()
            kind, lines = "markdown", []
        elif line.startswith("# %%"):
            flush()
            kind, lines = "code", []
        elif kind == "markdown":
            lines.append(line[2:] if line.startswith("# ") else line.lstrip("#"))
        else:
            lines.append(line)
    flush()
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    # Stable cell ids, so that regenerating an unchanged example changes nothing.
    for i, cell in enumerate(notebook.cells):
        cell["id"] = f"cell-{i}"
    return notebook


def main():
    for name in EXAMPLES:
        notebook = notebook_of((HERE / f"{name}.py").read_text())
        nbformat.write(notebook, HERE / f"{name}.ipynb")


if __name__ == "__main__":
    main()
