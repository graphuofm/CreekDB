"""AP-22: the examples and their notebooks run, in order, one GPU process at a time. Each example
checks its own answers with assert. Run by ctest as python.examples in conda env creekdb-py.
"""
import os
import pathlib
import subprocess
import sys
import unittest

import nbclient
import nbformat

EXAMPLES_DIR = pathlib.Path(__file__).resolve().parents[2] / "examples" / "python"
sys.path.insert(0, str(EXAMPLES_DIR))
import make_notebooks  # noqa: E402


class Examples(unittest.TestCase):
    pass


def add(name):
    def test_script(self):
        done = subprocess.run(
            [sys.executable, "-B", str(EXAMPLES_DIR / f"{name}.py")],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=EXAMPLES_DIR,
        )
        self.assertEqual(done.returncode, 0, done.stdout[-2000:] + done.stderr[-4000:])
        self.assertIn(f"{name}: ok", done.stdout)

    def test_notebook(self):
        path = EXAMPLES_DIR / f"{name}.ipynb"
        notebook = nbformat.read(path, as_version=4)
        expected = make_notebooks.notebook_of((EXAMPLES_DIR / f"{name}.py").read_text())
        self.assertEqual(
            [c["source"] for c in notebook.cells],
            [c["source"] for c in expected.cells],
            f"{path.name} is out of date: run make_notebooks.py",
        )
        client = nbclient.NotebookClient(
            notebook, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(EXAMPLES_DIR)}}
        )
        client.execute()
        printed = "".join(
            output.get("text", "") for cell in notebook.cells if cell["cell_type"] == "code" for output in cell["outputs"]
        )
        self.assertIn(f"{name}: ok", printed)

    setattr(Examples, f"test_{name}_script", test_script)
    setattr(Examples, f"test_{name}_notebook", test_notebook)


for example in make_notebooks.EXAMPLES:
    add(example)


if __name__ == "__main__":
    unittest.main()
