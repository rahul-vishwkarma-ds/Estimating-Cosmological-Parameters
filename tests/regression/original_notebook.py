"""
original_notebook.py
====================
Runs cells of the original notebook, so the tests compare the package with the code behind the report.

    names = run_cells([25], np=np, camb=camb)      # {"likelihood": <function>, ...}
"""

import json

from cosmo_abi.config import PROJECT_ROOT

NOTEBOOK = PROJECT_ROOT / "archive" / "Final.ipynb"


def run_cells(numbers, replace=None, **names):
    """Execute the cells with the given global names; replace: {old text: new text} in their source."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    for number in numbers:
        source = "".join(cells[number]["source"])
        for old, new in (replace or {}).items():
            source = source.replace(old, new)
        exec(compile(source, f"Final.ipynb cell {number}", "exec"), names)
    return names
