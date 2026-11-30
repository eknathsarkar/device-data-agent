"""Build docs/Device Data Agent - User Manual.pdf from docs/USER_GUIDE.md (same text and pictures).

Maintainer tool, not needed to run the app.  Needs:  pip install markdown playwright  and  playwright install chromium
Usage:  python tools/build_manual_pdf.py
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SRC = DOCS / "USER_GUIDE.md"
OUT = DOCS / "Device Data Agent - User Manual.pdf"

CSS = """
@page { size: Letter; margin: 0.65in 0.7in 0.75in 0.7in; }
body { font-family: Arial, "Liberation Sans", Helvetica, sans-serif; font-size: 10.5pt; line-height: 1.42; color: #1a1a1a; }
h1 { color: #C00000; font-size: 22pt; margin: 0 0 8pt; }
h2 { color: #C00000; font-size: 15pt; margin: 20pt 0 6pt; break-after: avoid; }
h3 { color: #003057; font-size: 12pt; margin: 12pt 0 4pt; break-after: avoid; }
p, li { margin: 3pt 0; }
a { color: #1858a0; text-decoration: none; }
img { max-width: 100%; border: 1px solid #d6dbd4; border-radius: 4px; margin: 6pt 0; page-break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 9.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #c9ccd1; padding: 3pt 6pt; vertical-align: top; text-align: left; }
th { background: #e8edf3; color: #003057; }
code { font-family: Consolas, "Liberation Mono", monospace; font-size: 9pt; background: #f4f4f2; padding: 0 2pt; }
pre { background: #f4f4f2; padding: 6pt 8pt; border-radius: 4px; }
pre code { background: none; }
blockquote { margin: 6pt 0; padding: 4pt 10pt; border-left: 4px solid #eb6834; background: #fdf3ee; }
hr { display: none; }
"""


def gh_slug(value: str, separator: str = "-") -> str:
    """GitHub's heading anchors, so the contents links work in the PDF as on GitHub."""
    v = re.sub(r"<[^>]+>", "", value).strip().lower()
    v = re.sub(r"[^\w\- ]", "", v)
    return v.replace(" ", separator)


def main():
    html_body = markdown.markdown(SRC.read_text(encoding="utf-8"),
                                  extensions=["tables", "fenced_code", "sane_lists", "toc"],
                                  extension_configs={"toc": {"slugify": gh_slug}})
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html_body}</body></html>"
    page_file = DOCS / "_manual_build.html"
    page_file.write_text(html, encoding="utf-8")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(page_file.as_uri(), wait_until="load")
            page.pdf(path=str(OUT), format="Letter", print_background=True, display_header_footer=True,
                     header_template="<span></span>",
                     footer_template=("<div style='width:100%;font-family:Arial,sans-serif;font-size:8pt;color:#7f8285;"
                                      "padding:0 0.7in;display:flex;justify-content:space-between'>"
                                      "<span>Device Data Agent · User Manual</span>"
                                      "<span><span class='pageNumber'></span> / <span class='totalPages'></span></span></div>"),
                     margin={"top": "0.65in", "bottom": "0.75in", "left": "0.7in", "right": "0.7in"})
            browser.close()
    finally:
        page_file.unlink(missing_ok=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
