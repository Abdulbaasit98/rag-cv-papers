"""Extract plain text from the PDFs in pdfs/ into corpus/ using poppler's pdftotext.

Run once after placing the papers in pdfs/:
    python scripts/extract_text.py
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "corpus"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for pdf in sorted((ROOT / "pdfs").glob("*.pdf")):
        dst = OUT / f"{pdf.stem}.txt"
        subprocess.run(["pdftotext", "-layout", str(pdf), str(dst)], check=True)
        print(f"extracted {pdf.name} -> {dst.name}")


if __name__ == "__main__":
    main()
