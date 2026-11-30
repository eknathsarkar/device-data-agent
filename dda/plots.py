"""Curve series for interactive screening (Plotly) and publication export (Matplotlib).

Colour rules: selected devices take a validated categorical palette in fixed order (max 8);
ordered families (Vg steps, frequencies) take a single-hue ordinal ramp; return sweeps are dashed.
No dual y-axes: log and linear transfer curves are drawn as side-by-side panels.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Group style (Datta group slides): Origin-like boxed axes, inward ticks on all four sides, Arial,
# navy axis titles, thick lines, frameless legends. Categorical colours follow the group deck
# (blue, brown-orange, green, ochre ...) reordered so that every adjacent pair stays distinguishable
# under colour-vision deficiency (validated: worst adjacent CVD ΔE 9.0, all slots >= 3:1 on white).
CATEGORICAL = ["#1858a0", "#b85800", "#6a4c9c", "#107850", "#c08a00", "#b0306e", "#009c8e", "#c00000"]
# ordered families (bias steps, frequencies, pad sizes): light -> dark blue, as in the group deck
ORDINAL = ["#a7ccf2", "#7eb2ea", "#5596e0", "#3478d0", "#1f5aa8", "#16427e", "#0e2a54"]
FLAG = "#c00000"
PASS = "#1858a0"
MUTED = "#8a8a8a"
NAVY = "#002060"

from matplotlib import font_manager  # noqa: E402

_AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
# Arial on Windows/macOS; Liberation Sans (metric-compatible with Arial) on Linux / Streamlit Cloud
FONT = next((f for f in ("Arial", "Liberation Sans", "Helvetica") if f in _AVAILABLE), "DejaVu Sans")

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": [FONT, "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.default": "regular", "mathtext.fontset": "custom", "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic", "mathtext.bf": f"{FONT}:bold",
    "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11,
    "axes.labelcolor": NAVY, "axes.titlecolor": NAVY, "axes.edgecolor": "black",
    "axes.linewidth": 1.6, "lines.linewidth": 2.4, "lines.markersize": 7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 7, "ytick.major.size": 7, "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.minor.width": 1.2, "ytick.minor.width": 1.2,
    "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.frameon": False, "legend.handlelength": 1.8, "axes.grid": False,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
}


@dataclass
class Series:
    x: np.ndarray
    y: np.ndarray
    label: str
    color: str
    dash: bool = False
    group: str = ""


def ordinal_colors(n: int) -> list[str]:
    if n <= 1:
        return [ORDINAL[4]]
    idx = np.linspace(0, len(ORDINAL) - 1, n).round().astype(int)
    return [ORDINAL[i] for i in idx]


# ----------------------------------------------------------------- building series from devices
def axis_labels(mtype: str, W_um, area_cm2, x: str = "V", y: str = "I") -> tuple[str, str]:
    if mtype == "IdVg":
        return "$V_{G}$ (V)", "$|I_{D}|$ (A/µm)" if W_um else "$|I_{D}|$ (A)"
    if mtype == "IdVd":
        return "$V_{D}$ (V)", "$|I_{D}|$ (µA/µm)" if W_um else "$|I_{D}|$ (A)"
    if mtype == "CV":
        return "$V_{G}$ (V)", "C/A (µF/cm²)" if area_cm2 else "C (pF)"
    return x, y


def device_series(devices, mtype: str, W_um=None, area_cm2=None, flagged=(), x=None, y=None,
                  abs_y=False, color_mode="device", sweep_filter=None, show_return=True,
                  geo_by_dev: dict | None = None) -> list[Series]:
    """color_mode: 'device' (categorical per device), 'family' (ordinal per stepped bias), 'screen' (flagged red).
    geo_by_dev overrides W_um / area_cm2 per device ({name: {'W':..., 'area':...}})."""
    out = []
    ncat = len(CATEGORICAL)
    for di, dev in enumerate(devices):
        g = (geo_by_dev or {}).get(dev.name, {})
        W_dev = g.get("W", W_um)
        A_dev = g.get("area", area_cm2)
        main_dir = _main_direction(dev, mtype)
        sweeps = [sw for sw in dev.sweeps if (sweep_filter is None or sweep_filter(sw))
                  and (show_return or sw.direction == main_dir or not _has_both(dev, sw))]
        loops = sorted({sw.loop for sw in sweeps})
        fam = ordinal_colors(len(loops))
        for sw in sweeps:
            df = sw.df
            W_um, area_cm2 = W_dev, A_dev
            if mtype == "IdVg" and {"Vg", "Id"} <= set(df):
                xx, yy = df["Vg"].to_numpy(float), np.abs(df["Id"].to_numpy(float)) / (W_um or 1.0)
            elif mtype == "IdVd" and {"Vd", "Id"} <= set(df):
                xx, yy = df["Vd"].to_numpy(float), np.abs(df["Id"].to_numpy(float)) / (W_um or 1.0) * (1e6 if W_um else 1.0)
            elif mtype == "CV" and {"V", "C"} <= set(df):
                xx = df["V"].to_numpy(float)
                yy = df["C"].to_numpy(float) / area_cm2 * 1e6 if area_cm2 else df["C"].to_numpy(float) * 1e12
            elif x and y and {x, y} <= set(df):
                xx, yy = df[x].to_numpy(float), df[y].to_numpy(float)
                yy = np.abs(yy) if abs_y else yy
            else:
                continue
            cond = ", ".join(f"{k}={v:g}" for k, v in sw.fixed.items())
            if color_mode == "screen":
                color = FLAG if dev.name in flagged else PASS
            elif color_mode == "family":
                color = fam[loops.index(sw.loop)]
            else:
                color = CATEGORICAL[di % ncat] if di < ncat else MUTED
            label = dev.name if color_mode != "family" else (cond or dev.name)
            if color_mode == "family" and len(devices) > 1:
                label = f"{dev.name}: {cond}" if cond else dev.name
            if color_mode == "screen":
                label = "flagged" if dev.name in flagged else "passed"
            dash = sw.direction != main_dir and _has_both(dev, sw)
            out.append(Series(xx, yy, label, color, dash, dev.name))
    return out


def _main_direction(dev, mtype: str) -> str:
    """Off->on direction for transistors (down for p-type), up otherwise."""
    if mtype == "IdVg":
        allv = np.concatenate([s.df["Vg"].to_numpy(float) for s in dev.sweeps if "Vg" in s.df] or [np.zeros(1)])
        alli = np.concatenate([s.df["Id"].to_numpy(float) for s in dev.sweeps if "Id" in s.df] or [np.zeros(1)])
        o = np.argsort(allv)
        a = np.abs(alli[o])
        k = max(3, a.size // 10)
        return "up" if np.median(a[-k:]) >= np.median(a[:k]) else "down"
    return "up"


def _has_both(dev, sw) -> bool:
    return any(s.loop == sw.loop and s.direction != sw.direction for s in dev.sweeps)


# ----------------------------------------------------------------- matplotlib (publication)
def publication_figure(series: list[Series], xlabel: str, ylabel: str, logy: bool = False,
                       linear_panel: bool = False, width_in: float = 3.4, height_in: float = 2.9,
                       legend: bool = True, title: str = "", ymin: float | None = None,
                       direct_labels: bool = False):
    with plt.rc_context(STYLE):
        ncols = 2 if (logy and linear_panel) else 1
        fig, axes = plt.subplots(1, ncols, figsize=(width_in * ncols, height_in), constrained_layout=True)
        axes = np.atleast_1d(axes)
        for k, ax in enumerate(axes):
            linear_twin = k == 1                                 # second panel: same data on a linear axis
            fac = 1e6 if (linear_twin and "(A/µm)" in ylabel) else 1.0
            seen = set()
            for s in series:
                lab = s.label if (s.label not in seen and not s.dash) else None
                seen.add(s.label)
                ax.plot(s.x, s.y * fac, color=s.color, ls="--" if s.dash else "-", label=lab)
            if k == 0 and logy:
                ax.set_yscale("log")
                if ymin:
                    ax.set_ylim(bottom=ymin)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel.replace("(A/µm)", "(µA/µm)") if fac != 1.0 else ylabel)
        labels = list(dict.fromkeys(s.label for s in series))
        if legend and len(labels) > 1:
            if direct_labels and len(labels) <= 10:
                ax = axes[0]
                if not logy:                                     # headroom so the top label stays inside the frame
                    lo, hi = ax.get_ylim()
                    ax.set_ylim(lo, hi + 0.12 * (hi - lo))
                for s in series:
                    if s.dash or s.label not in labels:
                        continue
                    labels.remove(s.label)
                    k = int(np.nanargmax(s.x))
                    ax.annotate(s.label, (s.x[k], s.y[k]), xytext=(-4, 3), textcoords="offset points",
                                ha="right", va="bottom", fontsize=10, color="#1a1a1a")
            else:
                axes[0].legend(loc="best", handlelength=1.6)
        if any(s.dash for s in series):
            x0, y0, ha, va = _free_corner(axes[-1])
            axes[-1].text(x0, y0, "dashed: return sweep", transform=axes[-1].transAxes,
                          ha=ha, va=va, fontsize=9, color="#555555")
        if title:
            fig.suptitle(title)
    return fig


def _free_corner(ax):
    """Axes-fraction position of the corner with the fewest plotted points (for a small note)."""
    pts = []
    for line in ax.get_lines():
        xy = ax.transAxes.inverted().transform(ax.transData.transform(np.column_stack(line.get_data())))
        pts.append(xy[np.all(np.isfinite(xy), axis=1)])
    pts = np.vstack(pts) if pts else np.empty((0, 2))
    corners = {(0.03, 0.97, "left", "top"): (pts[:, 0] < 0.45) & (pts[:, 1] > 0.8),
               (0.97, 0.97, "right", "top"): (pts[:, 0] > 0.55) & (pts[:, 1] > 0.8),
               (0.03, 0.03, "left", "bottom"): (pts[:, 0] < 0.45) & (pts[:, 1] < 0.2),
               (0.97, 0.03, "right", "bottom"): (pts[:, 0] > 0.55) & (pts[:, 1] < 0.2)}
    return min(corners, key=lambda c: int(corners[c].sum()))


def parameter_figure(values: dict, ylabel: str, width_in: float = 3.4, height_in: float = 2.9):
    """Strip + box plot of one parameter across selected devices (values: {device: value})."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(width_in, height_in), constrained_layout=True)
        y = np.array([v for v in values.values() if np.isfinite(v)], float)
        if y.size:
            ax.boxplot(y, positions=[0], widths=0.4, showfliers=False,
                       medianprops={"color": "#191919"}, boxprops={"color": "#666666"},
                       whiskerprops={"color": "#666666"}, capprops={"color": "#666666"})
            jitter = np.linspace(-0.12, 0.12, y.size) if y.size > 1 else np.zeros(1)
            ax.plot(jitter, y, "o", ms=8, mfc=CATEGORICAL[0], mec="black", mew=0.8, ls="none")
            ax.text(0.98, 0.98, f"n = {y.size}\nmedian = {np.median(y):.4g}\nσ = {np.std(y, ddof=1) if y.size > 1 else 0:.3g}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.set_xticks([])
        ax.minorticks_off()
        ax.yaxis.set_minor_locator(matplotlib.ticker.AutoMinorLocator())
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.5, 0.5)
    return fig


def export(fig, fmt: str) -> bytes:
    buf = io.BytesIO()
    with plt.rc_context(STYLE):
        fig.savefig(buf, format=fmt, dpi=600 if fmt in ("png", "tiff") else None)
    return buf.getvalue()


# ----------------------------------------------------------------- plotly (interactive screening)
def plotly_figure(series: list[Series], xlabel: str, ylabel: str, logy: bool = False, height: int = 420):
    import plotly.graph_objects as go
    fig = go.Figure()
    shown = set()
    for s in series:
        who = s.group if s.group and s.group != s.label else s.label
        fig.add_trace(go.Scatter(
            x=s.x, y=s.y, mode="lines", name=s.label, legendgroup=s.label,
            showlegend=s.label not in shown,
            line=dict(color=s.color, width=2, dash="dash" if s.dash else "solid"),
            hovertemplate=f"<b>{who}</b><br>x=%{{x:.4g}}<br>y=%{{y:.4g}}<extra>{s.label}</extra>",
        ))
        shown.add(s.label)
    clean = lambda t: t.replace("$", "").replace("{", "").replace("}", "").replace("_", "")
    axis = dict(showline=True, linecolor="black", linewidth=1.6, mirror="ticks", ticks="inside", ticklen=6,
                tickwidth=1.4, tickcolor="black", showgrid=False, zeroline=False,
                title_font=dict(color=NAVY, size=15), tickfont=dict(color="black", size=12))
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), hovermode="closest",
                      template="simple_white", font=dict(family="Arial, Liberation Sans, sans-serif"),
                      xaxis_title=clean(xlabel), yaxis_title=clean(ylabel),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    if logy:
        fig.update_yaxes(type="log", exponentformat="power")
    return fig
