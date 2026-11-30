"""Hand-off to OriginPro.

1) Origin-ready CSV (works everywhere): XY column pairs with three header rows
   (Long Name / Units / Comments). In Origin: Data > Import from File > Single ASCII,
   header lines: 1 = Long Name, 2 = Units, 3 = Comments.
2) Direct automation through the `originpro` package (Windows + local Origin 2021 or later):
   one worksheet per curve, all curves in one graph layer, axis titles and log scale set,
   project (.opju) and a 600-dpi-class PNG saved next to each other.
   API per https://docs.originlab.com/originpro/ (new_sheet, from_list, new_graph, add_plot,
   GLayer.yscale = 'log10', GLayer.axis('x').title, GPage.save_fig, op.save).
"""
from __future__ import annotations

import csv
import io
import platform
import re
from pathlib import Path

import numpy as np


def _plain(label: str) -> str:
    """Matplotlib mathtext -> plain text for Origin titles."""
    return re.sub(r"[\$\{\}_]", "", label)


def origin_csv(series, xlabel: str, ylabel: str) -> bytes:
    xname, xunit = _split(_plain(xlabel))
    yname, yunit = _split(_plain(ylabel))
    n = max((len(s.x) for s in series), default=0)
    long_names, units, comments, cols = [], [], [], []
    for s in series:
        tag = s.label + (" (return)" if s.dash else "")
        long_names += [xname, yname]
        units += [xunit, yunit]
        comments += [tag, tag]
        cols += [np.asarray(s.x, float), np.asarray(s.y, float)]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(long_names)
    w.writerow(units)
    w.writerow(comments)
    for r in range(n):
        w.writerow([f"{c[r]:.8g}" if r < c.size else "" for c in cols])
    return buf.getvalue().encode()


def _split(label: str) -> tuple[str, str]:
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", label)
    return (m.group(1).strip(), m.group(2).strip()) if m else (label, "")


def origin_available() -> tuple[bool, str]:
    if platform.system() != "Windows":
        return False, "Direct Origin export needs Windows with Origin 2021+ (run the app locally on your PC)."
    try:
        import originpro  # noqa: F401
    except Exception as exc:                                  # not installed or Origin missing
        return False, f"originpro not available ({exc.__class__.__name__}); pip install originpro"
    return True, "originpro found"


def send_to_origin(series, xlabel: str, ylabel: str, logy: bool, out_dir: str | Path, name: str = "dda_export",
                   show: bool = False) -> dict:
    import originpro as op
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    op.set_show(show)
    xname, xunit = _split(_plain(xlabel))
    yname, yunit = _split(_plain(ylabel))
    graph = op.new_graph(template="line")
    gl = graph[0]
    for s in series:
        wks = op.new_sheet(type="w", lname=(s.label + (" return" if s.dash else ""))[:60])
        wks.from_list(0, list(map(float, s.x)), lname=xname, units=xunit)
        wks.from_list(1, list(map(float, s.y)), lname=yname, units=yunit)
        gl.add_plot(wks, coly=1, colx=0, type="l")
    if logy:
        gl.yscale = "log10"
    gl.rescale()
    gl.axis("x").title = _plain(xlabel)
    gl.axis("y").title = _plain(ylabel)
    png = out / f"{name}.png"
    opju = out / f"{name}.opju"
    try:
        graph.save_fig(str(png), width=2400)
    except TypeError:                                         # older originpro without the width argument
        graph.save_fig(str(png))
    op.save(str(opju))
    if not show:
        op.exit()
    return {"png": str(png), "opju": str(opju)}
