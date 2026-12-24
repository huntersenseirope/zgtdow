"""Compile reports/report.tex to PDF."""

import shutil
import subprocess
import sys
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main():
    if shutil.which("pdflatex") is None:
        sys.exit("pdflatex was not found. Install a LaTeX distribution first.")
    # Two passes so that cross-references and the contents settle.
    for _ in range(2):
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
            cwd=REPORTS,
            check=True,
        )


if __name__ == "__main__":
    main()
