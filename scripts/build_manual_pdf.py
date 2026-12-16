#!/usr/bin/env python3
"""Compile GUI4RFqc HTML user manuals into publication-grade PDFs using Headless Chrome."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"

CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    shutil.which("google-chrome"),
    shutil.which("chromium"),
    shutil.which("chromium-browser"),
)


def find_chrome() -> str:
    for candidate in CHROME_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise FileNotFoundError("Google Chrome or Chromium is required to render the PDF manuals.")


def render_pdf(chrome: str, html_path: Path, pdf_path: Path) -> None:
    html_uri = html_path.resolve().as_uri()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--allow-file-access-from-files",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_uri,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size < 10_000:
        raise RuntimeError(
            f"PDF render failed for {html_path.name} (rc={result.returncode}): {result.stderr}"
        )
    print(f"Rendered {pdf_path.name} ({pdf_path.stat().st_size / 1024:.1f} KiB)", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs-dir", type=Path, default=DOCS_DIR)
    args = parser.parse_args(argv)
    docs = args.docs_dir.expanduser().resolve()
    chrome = find_chrome()
    pairs = (
        (docs / "manual_en.html", docs / "GUI4RFqc_User_Manual_EN.pdf"),
        (docs / "manual_zh.html", docs / "GUI4RFqc_User_Manual_ZH.pdf"),
    )
    for html_path, pdf_path in pairs:
        if not html_path.is_file():
            raise FileNotFoundError(f"Missing manual HTML source: {html_path}")
        render_pdf(chrome, html_path, pdf_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
