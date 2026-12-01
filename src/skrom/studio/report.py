"""ROM report of a studio problem: every result plot in one self-contained page, plus a PDF.

TL;DR
-----
``build_report()`` (run inside ``problem_<name>/``) reads what the stages stored in ``studio/``
(fom, split, basis, rom, hyper, compare, learn, sweep, query, derived quantities), draws the figures with
matplotlib and the FOM | ROM | error fields with PyVista (``render.plot_side``), and writes

* ``results/report.html``: one file, figures embedded, prints cleanly to PDF;
* ``results/report.pdf``: a cover page with the tables, then one figure per page;
* ``results/report_figures/*.png``: every figure on its own, for papers and slides.
"""

import base64
import html
import io
import json
import time
from pathlib import Path

import numpy as np

STUDIO = Path("studio")
RES = Path("results")

# one quiet palette for every figure and the page
INK, MUTED, FAINT, GRID, LINE = "#1f2328", "#5f6872", "#9aa4ae", "#eef1f4", "#d5dbe1"
C_TRAIN, C_VAL, C_TEST, C_ACC = "#2f6690", "#d9822b", "#c0392b", "#2e8b57"
C_TRAIN_SOFT, C_TEST_SOFT = "#dbe7f1", "#f4d9d5"


def _load(name):
    f = STUDIO / f"{name}.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except (OSError, ValueError):
        return None


def _fmt(v):
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "-"
        return "0" if v == 0 else (f"{v:.4g}" if 1e-3 <= abs(v) < 1e5 else f"{v:.3e}")
    return str(v)


def _style(plt):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.titlepad": 10, "axes.labelsize": 9, "axes.labelcolor": MUTED, "axes.edgecolor": LINE,
        "axes.linewidth": 0.8, "axes.facecolor": "white", "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "ytick.minor.size": 0,
        "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "figure.dpi": 110, "savefig.dpi": 200, "axes.prop_cycle": __import__("cycler").cycler(color=[C_TRAIN, C_TEST, C_ACC, C_VAL, "#7b5ea7", "#3a8fb7"]),
    })


def _note(ax, text, loc="right"):
    """A small muted note above the plot area, on the title line (never over the data)."""
    ax.text(1.0 if loc == "right" else 0.0, 1.0, text, transform=ax.transAxes, ha=loc, va="bottom", fontsize=8, color=MUTED)


def _log_if_spread(ax, y):
    y = np.asarray(y, float)
    y = y[np.isfinite(y) & (y > 0)]
    if y.size and y.max() > 20 * y.min():
        ax.set_yscale("log")
        return True
    return False


def _lollipop(ax, y, color, label=None, median=True, log=True):
    """A positive quantity per run (errors): stems and dots on a log axis, a dashed median."""
    y = np.asarray(y, float)
    n = y.size
    finite = np.isfinite(y)
    x = np.flatnonzero(finite) + 1
    y = np.maximum(y[finite], 1e-16)
    if not y.size:
        _note(ax, "No finite measurements")
        return
    if log:
        ax.set_yscale("log")
    else:
        log = _log_if_spread(ax, y)
    base = 0.0
    if not log:
        ax.vlines(x, base, y, color=color, lw=1.4, alpha=0.55)
    ax.plot(x, y, "o", color=color, ms=5.5, mec="white", mew=0.8, label=label, zorder=3)
    if median and y.size > 1:
        m = float(np.median(y))
        ax.axhline(m, color=color, ls=(0, (4, 3)), lw=0.9, alpha=0.8)
        _note(ax, f"median {_fmt(m)} (dashed)")
    if not log:
        ax.set_ylim(0, 1.18 * y.max())
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False)
    else:
        lo_, hi_ = np.log10(y.min()), np.log10(y.max())
        span = max(hi_ - lo_, 1.0)                        # at least one decade, so close values do not fill the axes
        ax.set_ylim(10 ** (lo_ - 0.35 * span), 10 ** (hi_ + 0.35 * span))
        ax.vlines(x, 10 ** (lo_ - 0.35 * span), y, color=color, lw=1.4, alpha=0.55)
    ticks = np.arange(1, n + 1)
    ax.set_xticks(ticks if n <= 20 else ticks[::max(1, n // 10)])
    ax.set_xlim(0.4, n + 0.6)


def _times(v):
    """A speed-up as people read it: 1,797x, 38.9x, 0.42x."""
    v = float(v)
    return f"{v:,.0f}×" if v >= 100 else f"{v:.3g}×"


def _parity(ax, f, r, label):
    f, r = np.asarray(f, float).ravel(), np.asarray(r, float).ravel()
    lo, hi = min(f.min(), r.min()), max(f.max(), r.max())
    pad = max(0.05 * (hi - lo), 0.02 * max(abs(lo), abs(hi)), 1e-30)   # differences far below the values sit on the diagonal
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=FAINT, ls=(0, (4, 3)), lw=1)
    ax.plot(f, r, "o", color=C_TRAIN, ms=6, mec="white", mew=0.8, zorder=3)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, axis="both")
    ax.ticklabel_format(useOffset=False)
    ax.locator_params(nbins=4)
    ax.set_xlabel("full model")
    ax.set_ylabel("ROM")
    ax.set_title(f"{label}: parity")


def _strip(ax, P, groups, pn):
    """Samples of one parameter: one row per set."""
    rows = [g for g in groups if g[0].any()]
    for j, (m, lab, c, mk) in enumerate(rows):
        y = len(rows) - 1 - j
        ax.axhline(y, color=GRID, lw=1, zorder=0)
        ax.scatter(P[m, 0], np.full(m.sum(), y), s=34, marker=mk, color=c, edgecolors="white", linewidths=0.7, zorder=3)
    ax.set_yticks(range(len(rows))[::-1], [f"{lab}  ({int(m.sum())})" for m, lab, _, _ in rows])
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(pn[0] if pn else "mu1")


def _line_fields(plt, render, view, basis):
    """1D study: full model and reduced models as curves, and |FOM − ROM| (the PyVista panels need a 2D/3D mesh)."""
    x = np.asarray(basis.mesh.p[0], float)
    order = np.argsort(x)
    mag = lambda v: np.linalg.norm(v, axis=0) if v.shape[0] > 1 else v[0]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4))
    style = {"fom": dict(color=INK, lw=2.2), "rom": dict(color=C_TEST, lw=1.4, ls=(0, (5, 3))),
             "hyper": dict(color=C_VAL, lw=1.4, ls=(0, (1.5, 2)))}
    estyle = {"err": C_TEST, "herr": C_VAL, "hdiff": "#7b5ea7"}
    ncomp = 1
    for k, title, vals in render.side_fields(view, basis):
        vals = np.asarray(vals, float)
        ncomp = vals.shape[0]
        a = mag(vals)[order]
        if k in estyle:
            axs[1].plot(x[order], a, color=estyle[k], lw=1.4, label=title)
        else:
            axs[0].plot(x[order], a, label=title, **style.get(k, {}))
    axs[0].set_title("Solution")
    axs[0].set_ylabel("u" if ncomp == 1 else "|u|")
    axs[1].set_title("Absolute error")
    axs[1].set_ylabel("|FOM − ROM|")
    axs[1].ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False)
    for ax in axs:
        ax.set_xlabel("x")
        ax.grid(True, axis="both")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=3)
    fig.tight_layout()
    return fig


class Report:
    """Collects sections (heading, text, tables, figures) and writes HTML, PDF and PNG files."""

    def __init__(self, title):
        self.title, self.sections, self.figs = title, [], []
        RES.mkdir(exist_ok=True)
        self.fig_dir = RES / "report_figures"
        self.fig_dir.mkdir(exist_ok=True)
        for f in self.fig_dir.glob("*.png"):
            f.unlink()

    def section(self, title, lead=""):
        self.sections.append({"title": title, "lead": lead, "items": []})

    def text(self, s):
        self.sections[-1]["items"].append(("text", s))

    def table(self, header, rows, caption=""):
        self.sections[-1]["items"].append(("table", (header, rows, caption)))

    def figure(self, fig, name, caption):
        """Matplotlib figure: saved as PNG, embedded in the page, appended to the PDF."""
        n = len(self.figs) + 1
        png = self.fig_dir / f"fig{n:02d}_{name}.png"
        from matplotlib.ticker import MaxNLocator
        for ax in fig.axes:                               # counts (modes, runs, steps) get whole-number ticks
            if ax.get_xlabel() in ("mode", "modes", "run", "test run", "time step", "training runs", "iteration") and ax.get_xscale() == "linear":
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        fig.savefig(png, bbox_inches="tight", facecolor="white", pad_inches=0.12)
        self.figs.append((fig, n, caption))
        self.sections[-1]["items"].append(("img", (png, n, caption)))

    def image(self, png_bytes, name, caption):
        """A picture made elsewhere (PyVista screenshot)."""
        n = len(self.figs) + 1
        png = self.fig_dir / f"fig{n:02d}_{name}.png"
        png.write_bytes(png_bytes)
        self.figs.append((png, n, caption))
        self.sections[-1]["items"].append(("img", (png, n, caption)))

    # ------------------------------------------------------------------ writers
    @staticmethod
    def _table_html(h, rows, cap):
        e = html.escape
        if list(h) == ["", ""] or (len(h) == 2 and h[0] == "" and h[1] in ("", "value")):   # facts: a definition list
            items = "".join(f"<dt>{e(str(k))}</dt><dd class='{'num' if isinstance(v, (int, float, np.number)) and not isinstance(v, bool) else ''}'>{e(_fmt(v))}</dd>"
                            for k, v in rows)
            return f"<div class='block facts'>{f'<div class=bh>{e(cap)}</div>' if cap else ''}<dl>{items}</dl></div>"
        num = lambda c: " class='num'" if isinstance(c, (int, float, np.number)) and not isinstance(c, bool) else ""
        head = "".join(f"<th{' class=num' if all(isinstance(r[j], (int, float, np.number)) and not isinstance(r[j], bool) for r in rows if j < len(r)) and rows else ''}>{e(str(c))}</th>"
                       for j, c in enumerate(h))
        body = "".join("<tr>" + "".join(f"<td{num(c)}>{e(_fmt(c))}</td>" for c in r) + "</tr>" for r in rows)
        return (f"<div class='block'>{f'<div class=bh>{e(cap)}</div>' if cap else ''}"
                f"<div class='tw'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></div>")

    def write_html(self, cards, meta):
        e = html.escape
        toc = "".join(f"<li><a href='#s{i}'><span class='n'>{i + 1}</span>{e(s['title'])}</a></li>" for i, s in enumerate(self.sections))
        body = []
        for i, s in enumerate(self.sections):
            body.append(f"<section id='s{i}'><h2><span class='n'>{i + 1}</span>{e(s['title'])}</h2>"
                        + (f"<p class='lead'>{e(s['lead'])}</p>" if s["lead"] else ""))
            group = []                                    # consecutive tables sit side by side where they fit

            def flush():
                if group:
                    body.append("<div class='tables'>" + "".join(group) + "</div>")
                    group.clear()
            for kind, x in s["items"]:
                if kind == "table":
                    group.append(self._table_html(*x))
                    continue
                flush()
                if kind == "text":
                    body.append(f"<p class='note'>{e(x)}</p>")
                else:
                    png, n, cap = x
                    b64 = base64.b64encode(png.read_bytes()).decode()
                    body.append(f"<figure><img src='data:image/png;base64,{b64}' alt='{e(cap)}'>"
                                f"<figcaption><b>Figure {n}.</b> {e(cap)}</figcaption></figure>")
            flush()
            body.append("</section>")
        card = "".join(f"<div class='card {e(c)}'><div class='k'>{e(k)}</div><div class='v'>{e(v)}</div>"
                       + (f"<div class='s'>{e(sub)}</div>" if sub else "") + "</div>" for k, v, sub, c in cards)
        metal = "".join(f"<span>{e(m)}</span>" for m in meta)
        page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(self.title)}</title><style>
:root{{--ink:{INK};--muted:{MUTED};--line:#e1e6eb;--soft:#f6f8fa;--acc:{C_TRAIN};--ok:{C_ACC};--bad:{C_TEST}}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth}}
body{{margin:0;background:#f3f5f7;color:var(--ink);font:14.5px/1.6 "Segoe UI",system-ui,-apple-system,sans-serif;-webkit-font-smoothing:antialiased}}
.top{{background:linear-gradient(180deg,#fff 0,#fbfcfd 100%);border-bottom:1px solid var(--line)}}
.top .in{{max-width:1240px;margin:0 auto;padding:30px 28px 22px}}
.eyebrow{{font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--acc);font-weight:600}}
h1{{font-size:28px;line-height:1.25;margin:4px 0 6px;letter-spacing:-.01em}}
.meta{{display:flex;flex-wrap:wrap;gap:6px 14px;color:var(--muted);font-size:12.5px}}
.meta span+span::before{{content:"·";margin-right:14px;color:#c3cad1}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin-top:20px}}
.card{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px 14px;box-shadow:0 1px 2px rgba(16,24,40,.04);border-top:3px solid var(--acc)}}
.card.ok{{border-top-color:var(--ok)}}.card.bad{{border-top-color:var(--bad)}}.card.plain{{border-top-color:#c3cad1}}
.card .k{{font-size:11.5px;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}}
.card .v{{font-size:22px;font-weight:650;font-variant-numeric:tabular-nums;margin-top:2px}}
.card .s{{font-size:11.5px;color:var(--muted)}}
.wrap{{max-width:1240px;margin:0 auto;padding:24px 28px 64px;display:grid;grid-template-columns:220px minmax(0,1fr);gap:28px}}
nav{{position:sticky;top:18px;align-self:start;font-size:13px}}
nav .h{{font-size:11.5px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 8px 10px}}
nav ol{{list-style:none;margin:0;padding:0}}nav a{{display:flex;gap:8px;padding:5px 10px;border-radius:6px;color:var(--ink);text-decoration:none}}
nav a:hover{{background:#e9eef3}}nav .n,h2 .n{{display:inline-grid;place-items:center;min-width:20px;height:20px;border-radius:5px;background:#e3ebf2;color:var(--acc);font-size:11.5px;font-weight:600}}
main{{min-width:0}}
section{{background:#fff;border:1px solid var(--line);border-radius:12px;padding:20px 24px 22px;margin-bottom:18px;box-shadow:0 1px 2px rgba(16,24,40,.04)}}
h2{{display:flex;align-items:center;gap:10px;font-size:18px;margin:0 0 4px;letter-spacing:-.005em}}h2 .n{{min-width:24px;height:24px;font-size:12.5px}}
.lead{{color:var(--muted);margin:0 0 12px}}.note{{color:var(--muted);font-size:13px}}
.tables{{display:flex;flex-wrap:wrap;gap:16px;align-items:flex-start;margin:10px 0}}
.block{{flex:1 1 320px;min-width:0;max-width:100%}}.bh{{font-size:12px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:.05em;margin:0 0 6px}}
.facts dl{{display:grid;grid-template-columns:max-content 1fr;gap:0;margin:0;border:1px solid var(--line);border-radius:8px;overflow:hidden}}
.facts dt,.facts dd{{margin:0;padding:6px 12px;border-bottom:1px solid var(--line)}}.facts dt{{color:var(--muted);background:var(--soft)}}
.facts dt:nth-last-of-type(1),.facts dd:last-of-type{{border-bottom:0}}.facts dd.num{{font-variant-numeric:tabular-nums}}
.tw{{overflow-x:auto;border:1px solid var(--line);border-radius:8px}}table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{padding:6px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}}
thead th{{background:var(--soft);font-weight:600;color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}}
tbody tr:nth-child(even) td{{background:#fbfcfd}}tbody tr:last-child td{{border-bottom:0}}
th.num,td.num{{text-align:right}}td.num{{font-family:"Cascadia Mono",Consolas,ui-monospace,monospace;font-size:12.5px;font-variant-numeric:tabular-nums}}
figure{{margin:16px 0 4px;break-inside:avoid}}figure img{{display:block;max-width:100%;margin:0 auto;border-radius:8px}}
figcaption{{color:var(--muted);font-size:12.5px;margin-top:8px;padding-left:2px}}figcaption b{{color:var(--ink);font-weight:600}}
footer{{grid-column:2;color:var(--muted);font-size:12px;padding:4px 2px}}
@media (max-width:900px){{.wrap{{grid-template-columns:1fr;padding:16px}}nav{{position:static}}footer{{grid-column:1}}.top .in{{padding:22px 16px}}}}
@media print{{body{{background:#fff}}.wrap{{display:block;padding:0}}nav{{display:none}}section{{box-shadow:none;border:0;padding:0;margin:0 0 18px}}
h2{{break-after:avoid}}.top{{border:0}}.card{{box-shadow:none}}}}
</style></head><body>
<div class="top"><div class="in"><div class="eyebrow">scikit-rom studio · ROM report</div><h1>{e(self.title)}</h1><div class="meta">{metal}</div><div class="cards">{card}</div></div></div>
<div class="wrap"><nav><div class="h">Contents</div><ol>{toc}</ol></nav><main>
{''.join(body)}
</main><footer>Generated by scikit-rom studio on {time.strftime('%Y-%m-%d %H:%M')}. Every figure is also in results/report_figures/; the same report is in results/report.pdf.</footer></div>
</body></html>"""
        out = RES / "report.html"
        out.write_text(page, encoding="utf-8")
        return out

    def write_pdf(self, cards, meta):
        """A4 pages: a cover with the summary cards and every table, then one figure per page."""
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.patches import FancyBboxPatch
        out = RES / "report.pdf"
        W, H = 8.27, 11.69
        tables = [(s["title"], x) for s in self.sections for kind, x in s["items"] if kind == "table"]

        def new_page():
            f = plt.figure(figsize=(W, H))
            f.patch.set_facecolor("white")
            return f

        def footer(f, page):
            f.text(0.08, 0.03, self.title, fontsize=7.5, color=FAINT)
            f.text(0.92, 0.03, str(page), fontsize=7.5, color=FAINT, ha="right")

        with PdfPages(out) as pdf:
            page = 1
            fig = new_page()
            fig.add_artist(plt.Line2D([0.08, 0.92], [0.885, 0.885], color=C_TRAIN, lw=2, transform=fig.transFigure))
            fig.text(0.08, 0.94, "SCIKIT-ROM STUDIO · ROM REPORT", fontsize=8.5, color=C_TRAIN, weight="semibold")
            fig.text(0.08, 0.912, self.title, fontsize=17, weight="bold", color=INK)
            fig.text(0.08, 0.893, "   ·   ".join(meta), fontsize=8, color=MUTED)
            n = len(cards)
            cw, gap = (0.84 - 0.02 * (n - 1)) / max(n, 1), 0.02
            for j, (k, v, sub, cls) in enumerate(cards):
                x0 = 0.08 + j * (cw + gap)
                fig.add_artist(FancyBboxPatch((x0, 0.80), cw, 0.065, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                                              fc="#f6f8fa", ec="#e1e6eb", lw=0.8))
                fig.add_artist(plt.Line2D([x0 + 0.004, x0 + cw - 0.004], [0.865, 0.865], transform=fig.transFigure, lw=2.2,
                                          color={"ok": C_ACC, "bad": C_TEST, "plain": FAINT}.get(cls, C_TRAIN)))
                fig.text(x0 + 0.012, 0.847, k.upper(), fontsize=6.5, color=MUTED)
                fig.text(x0 + 0.012, 0.817, v, fontsize=12.5, weight="bold", color=INK)
            y = 0.76
            for title, (h, rows, cap) in tables:
                rows = [[_fmt(c) for c in r] for r in rows]
                kv = list(h) == ["", ""] or (len(h) == 2 and h[0] == "")
                body = rows if kv else [list(map(str, h))] + rows
                need = 0.03 + 0.0185 * len(body)
                if y - need < 0.07:
                    footer(fig, page)
                    pdf.savefig(fig)
                    plt.close(fig)
                    page += 1
                    fig, y = new_page(), 0.93
                fig.text(0.08, y, title + (f"  ·  {cap}" if cap else ""), fontsize=9.5, weight="semibold", color=INK)
                y -= 0.012
                ax = fig.add_axes([0.08, y - 0.0185 * len(body), 0.84, 0.0185 * len(body)])
                ax.axis("off")
                t = ax.table(cellText=body, loc="upper left", cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
                t.auto_set_font_size(False)
                t.set_fontsize(7.8)
                for (ri, ci), cell in t.get_celld().items():
                    cell.set_edgecolor("#e1e6eb")
                    cell.set_linewidth(0.6)
                    head = (not kv and ri == 0)
                    cell.set_facecolor("#f6f8fa" if head or (kv and ci == 0) else ("#fbfcfd" if ri % 2 == 0 else "white"))
                    cell.get_text().set_color(MUTED if head or (kv and ci == 0) else INK)
                    if head:
                        cell.get_text().set_weight("semibold")
                    try:
                        float(cell.get_text().get_text().replace(",", ""))
                        if not head and not kv:
                            cell.get_text().set_horizontalalignment("right")
                            cell._loc = "right"
                    except ValueError:
                        pass
                y -= 0.0185 * len(body) + 0.03
            footer(fig, page)
            pdf.savefig(fig)
            plt.close(fig)
            pg, top = None, 0.0                           # figures stacked down the page while they fit
            for f, n, cap in self.figs:
                if hasattr(f, "savefig"):
                    buf = io.BytesIO()
                    f.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
                    buf.seek(0)
                    img = plt.imread(buf)
                else:
                    img = plt.imread(f)
                h_w = img.shape[0] / img.shape[1]
                w = min(0.84, img.shape[1] / 200 / 10.8 * 0.84)   # one scale for all: a 10.8 in wide figure fills the width
                h = min(w * h_w * W / H, 0.70)
                w = h / h_w * H / W
                need = h + 0.075
                if pg is None or top - need < 0.06:
                    if pg is not None:
                        footer(pg, page)
                        pdf.savefig(pg)
                        plt.close(pg)
                    page += 1
                    pg, top = new_page(), 0.94
                pg.text(0.08, top - 0.012, f"Figure {n}", fontsize=9.5, weight="semibold", color=INK)
                ax = pg.add_axes([0.5 - w / 2, top - 0.02 - h, w, h])
                ax.imshow(img)
                ax.axis("off")
                pg.text(0.08, top - 0.042 - h, cap, fontsize=8, color=MUTED, wrap=True)
                top -= need + 0.02
            if pg is not None:
                footer(pg, page)
                pdf.savefig(pg)
                plt.close(pg)
        return out


def _param_names(rec, n):
    names = list((rec or {}).get("param_names") or [])
    return names + [f"mu{i + 1}" for i in range(len(names), n)]


# scikit-rom metric keys as the report shows them: (label, factor); relative errors are shown in %
_METRIC_LABELS = {
    "relative_L2_error": ("relative L2 error, all runs pooled (%)", 100.0),
    "time_avg_rel_L2_error": ("relative L2 error, mean over runs and time steps (%)", 100.0),
    "relative_Linf_error": ("relative max-norm error (%)", 100.0),
    "relative_energy_norm_error": ("relative H1-norm error (%)", 100.0),
    "L2_error": ("L2 error (RMS over runs of ‖FOM − ROM‖)", 1.0),
    "energy_norm_error": ("H1-norm error (RMS over runs)", 1.0),
    "Linf_error": ("max |FOM − ROM|", 1.0),
    "RMSE": ("RMSE (pointwise)", 1.0),
    "MAE": ("mean |FOM − ROM| (pointwise)", 1.0),
    "R2": ("R² (fraction of variance explained)", 1.0),
    "explained_variance": ("explained variance (fraction)", 1.0),
    "median_error": ("median |FOM − ROM| (pointwise)", 1.0),
    "p95_error": ("95th percentile |FOM − ROM| (pointwise)", 1.0),
    "median_signed_error": ("median signed error FOM − ROM (pointwise)", 1.0),
}
_METRIC_ALIASES = {"median_abs_error": "median_error", "p95_abs_error": "p95_error"}   # same values, older names


def _metric_rows(metrics, transient):
    """(undefined, [[label, value]]) of the scalar metrics: each quantity once, relative errors in %,
    the time average only for time-dependent problems; a study's own metrics keep their names."""
    und = metrics.get("undefined") or {}
    flat = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    for k, v in (metrics.get("quantiles") or {}).items():
        flat.setdefault(_METRIC_ALIASES.get(k, k), v)
    if not transient:
        flat.pop("time_avg_rel_L2_error", None)           # stationary: the mean of the per-run errors, the headline number
    rows = []
    for k, v in flat.items():
        label, factor = _METRIC_LABELS.get(k, (k, 1.0))
        if k in und or v is None:
            rows.append([label, "undefined"])
        else:
            try:
                rows.append([label, float(v) * factor])
            except (TypeError, ValueError):
                rows.append([label, str(v)])
    return {(_METRIC_LABELS.get(k, (k,))[0]): w for k, w in und.items() if transient or k != "time_avg_rel_L2_error"}, rows


def build_report(fields=True, n_fields=2, sweep=False):
    """Write results/report.html, report.pdf and report_figures/*.png; return the list of files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.patches import Patch
    _style(plt)

    study = json.loads(Path("study.json").read_text(encoding="utf-8")) if Path("study.json").exists() else {}
    rec, fom, split, basis, rom = _load("record"), _load("fom"), _load("split"), _load("basis"), _load("rom")
    hyper, learn, sweep_data, query, derived, greedy_data = (_load(k) for k in ("hyper", "learn", "sweep", "query", "derived", "greedy"))
    sweep_data = sweep_data if sweep else None          # optional: a sweep is only in the report when asked for
    # never report results from another version of the study, or built on replaced inputs (skrom.studio.lineage)
    from skrom.studio import lineage
    times_def = None
    try:
        import importlib
        problem_def = importlib.import_module("problem_def")
        version = getattr(problem_def.StudioProblem, "checkpoint_version", None)
        times_def = getattr(problem_def, "TIMES", None)
    except Exception:
        version = None
    why = lineage.check(version)
    compare = lineage.load_comparison(version)
    if rom is not None and "rom" in why:
        raise ValueError(f"the ROM results do not match the current study: {why['rom']}. Run Evaluate ROM again first.")
    fom, split, basis, hyper, learn, query, derived, sweep_data, greedy_data = (
        None if k in why else v for k, v in (("fom", fom), ("split", split), ("basis", basis), ("hyper", hyper), ("learn", learn),
                                             ("query", query), ("derived", derived), ("sweep", sweep_data), ("greedy", greedy_data)))
    if rom is None and not hyper:
        raise ValueError("the report needs a reduced model evaluated on the test runs: run Results > Evaluate ROM first")
    galerkin = rom is not None                          # without it, the report is built from the hyper-ROM results
    if not galerkin:
        derived = None                                  # derived quantities are computed from the Galerkin ROM solutions
    name = Path.cwd().name[8:] if Path.cwd().name.startswith("problem_") else Path.cwd().name
    R = Report(study.get("title") or name)
    err = np.asarray((rom or {}).get("rom_error_percent", []), float)
    valid_err = np.isfinite(err)
    measured_err = err[valid_err]
    spd = np.asarray((rom or {}).get("speed_up", []), float)
    Pte = np.asarray((rom or hyper).get("params_test", []), float)
    n_test = err.size if galerkin else len(np.asarray(hyper.get("rom_error_percent") or [], float))
    Pte = Pte.reshape(n_test, -1) if n_test and Pte.size else np.zeros((0, 0))
    transient = bool((rec or {}).get("transient")) or np.ndim((rom or hyper).get("error_steps") or []) == 2
    pn = _param_names(rec, Pte.shape[1] if Pte.ndim == 2 else 0)
    masks = split or fom or {}
    tr, va, te = (np.asarray(masks.get(k, []), bool) for k in ("train_mask", "val_mask", "test_mask"))
    greedy = bool((fom or {}).get("greedy"))
    setup_first = spd.size > 2 and spd[0] < 0.5 * float(np.median(spd[1:]))   # the first ROM solve also projects the operators

    # ---------------------------------------------------------------- 1 study
    R.section("Study", study.get("description") or "")
    rows = [["Problem", name], ["Category", (rec or {}).get("category", "")],
            ["Mesh", f"{(rec or {}).get('mesh_class', '')}, {_fmt((rec or {}).get('n_elements'))} elements, {_fmt((rec or {}).get('n_vertices'))} vertices"],
            ["Element", (rec or {}).get("element", "")], ["Degrees of freedom", (rec or {}).get("n_dofs")],
            ["Dirichlet dofs", (rec or {}).get("n_dirichlet")], ["Solver", (rec or {}).get("solver", "")],
            ["Time dependent", "yes" if (rec or {}).get("transient") else "no"]]
    R.table(["", ""], [r for r in rows if r[1] not in ("", "None", None)], "Problem")
    rng = np.asarray((rec or {}).get("param_range") or (fom or {}).get("param_range") or [], float).reshape(-1, 2)
    if rng.size:
        R.table(["Parameter", "lower", "upper"], [[pn[i] if i < len(pn) else f"mu{i + 1}", float(a), float(b)] for i, (a, b) in enumerate(rng)],
                "Parameter ranges")

    # ---------------------------------------------------------------- 2 sampling
    if fom:
        P = np.asarray(fom["params"], float).reshape(int(fom["n_samples"]), -1)
        lead = (f"{len(P)} full-model runs: {int(tr.sum())} chosen by the greedy loop, {int(te.sum())} test runs." if greedy
                else f"{len(P)} full-model runs: {int(tr.sum())} training, {int(va.sum())} validation, {int(te.sum())} test.")
        R.section("Sampling and data split", lead)
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"width_ratios": [1.35, 1]})
        ax = axs[0]
        groups = [(tr, "greedy solves" if greedy else "training", C_TRAIN, "o"), (va, "validation", C_VAL, "s"), (te, "test", C_TEST, "^")]
        groups = [(m if m.size == len(P) else np.zeros(len(P), bool), lab, c, mk) for m, lab, c, mk in groups]
        if P.shape[1] == 1:
            _strip(ax, P, groups, pn)
        else:
            ax.grid(True, axis="both")
            for m, lab, c, mk in groups:
                if m.any():
                    ax.scatter(P[m, 0], P[m, 1], color=c, marker=mk, s=38, label=f"{lab} ({int(m.sum())})", edgecolors="white", linewidths=0.7, zorder=3)
            ax.set_xlabel(pn[0])
            ax.set_ylabel(pn[1])
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3)
        ax.set_title("Parameter samples" + (" (first two parameters)" if P.shape[1] > 2 else ""))
        ax = axs[1]
        t = np.asarray(fom.get("fos_time", []), float)
        if t.size:
            cols = [C_TEST if (te.size == t.size and te[i]) else (C_VAL if va.size == t.size and va[i] else C_TRAIN) for i in range(t.size)]
            ax.bar(np.arange(1, t.size + 1), t, color=cols, width=0.72)
            ax.axhline(np.median(t), color=MUTED, ls=(0, (4, 3)), lw=0.9)
            _note(ax, f"median {t.mean() if t.size < 2 else np.median(t):.3g} s")
            ax.set_xlabel("run")
            ax.set_ylabel("seconds")
            ax.set_xlim(0.3, t.size + 0.7)
            ax.set_title("Full-model solve time")
            ax.legend(handles=[Patch(color=c, label=l) for c, l in ((C_TRAIN, "greedy" if greedy else "training"), (C_VAL, "validation"), (C_TEST, "test"))
                               if c in cols], loc="upper left", bbox_to_anchor=(0, -0.16), ncol=3)
        fig.tight_layout()
        R.figure(fig, "sampling", "Parameter samples by set, and the time of each full-model run.")

    # ---------------------------------------------------------------- 3 basis
    if basis and basis.get("singular_values"):
        s_all = np.asarray(basis["singular_values"], float)
        n_sel = int(basis["n_sel"])
        s = s_all[:max(4 * n_sel, 40)]                    # the part that matters; the tail is round-off
        R.section("Reduced basis", f"POD ({basis.get('algorithm', 'svd')}, {basis.get('centering', '')} centering, "
                  f"{basis.get('inner_product', 'euclidean')} inner product) of {basis.get('n_train_rows')} training snapshots; "
                  f"{n_sel} modes kept (selection: {basis.get('selection', 'tol')}, tolerance {_fmt(basis.get('tolerance'))}).")
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5))
        k = np.arange(1, s.size + 1)
        sv = np.maximum(s / s[0], 1e-17)
        ax = axs[0]
        ax.fill_between(k[:n_sel], sv[:n_sel], sv.min() / 3, color=C_TRAIN_SOFT, step=None, lw=0)
        ax.semilogy(k, sv, "-", color=C_TRAIN, lw=1.4)
        ax.semilogy(k[:n_sel], sv[:n_sel], "o", color=C_TRAIN, ms=4, mec="white", mew=0.6)
        ax.semilogy(k[n_sel:], sv[n_sel:], "o", color=FAINT, ms=3.5, mec="white", mew=0.5)
        ax.set_ylim(sv.min() / 3, 2)
        _note(ax, f"{n_sel} modes kept (shaded)")
        ax.set_xlabel("mode")
        ax.set_ylabel("σ_k / σ_1")
        ax.set_title("Singular value decay")
        ax = axs[1]
        # the quantity the mode selection compares with the tolerance (skrom.utils.reduced_basis.svd):
        # sqrt(sum_{j>=k} s_j^2 / sum_j s_j^2), stored as basis["relative_error"] on the whole spectrum
        rel = np.asarray(basis.get("relative_error") or [], float)
        if rel.size < s.size:
            tail = np.cumsum((s_all ** 2)[::-1])[::-1]
            rel = np.sqrt(tail / tail[0])
        cap = np.maximum(rel[:s.size], 1e-18)
        ax.semilogy(k, cap, "-o", ms=3.5, color=C_ACC, mec="white", mew=0.5)
        ax.axvline(n_sel, color=C_TEST, ls=(0, (4, 3)), lw=1)
        ax.annotate(f" {n_sel} modes", (n_sel, cap.max()), color=C_TEST, fontsize=8, va="top")
        if basis.get("tolerance"):
            ax.axhline(float(basis["tolerance"]), color=MUTED, ls=":", lw=1)
            ax.annotate("tolerance", (k[-1], float(basis["tolerance"])), color=MUTED, fontsize=7.5, ha="right", va="bottom")
        ax.set_xlabel("modes")
        ax.set_ylabel(r"$\sqrt{\sum_{j \geq k} \sigma_j^2 \,/\, \sum_j \sigma_j^2}$")
        ax.set_title("Relative truncation error (selection criterion)")
        fig.tight_layout()
        R.figure(fig, "basis", "Singular values of the training snapshots (modes kept shaded), and the relative truncation error "
                 "√(Σ σ_j² over j ≥ k / Σ σ_j² over all j), the quantity the mode selection compares with the tolerance (dotted)"
                 + (f"; first {s.size} of {s_all.size} modes shown." if s.size < s_all.size else "."))
        if basis.get("mode_curve"):
            c = [r for r in basis["mode_curve"] if r["n_modes"] <= max(4 * n_sel, 40)]
            fig, ax = plt.subplots(figsize=(6.5, 3.3))
            ax.semilogy([r["n_modes"] for r in c], [max(r.get("val_mean_pct", r.get("mean_pct", np.nan)), 1e-16) for r in c], "-o", ms=4, color=C_VAL, mec="white", mew=0.6)
            ax.axvline(n_sel, color=C_TEST, ls=(0, (4, 3)), lw=1)
            ax.set_xlabel("modes")
            ax.set_ylabel("validation error (%)")
            ax.set_title("Mode convergence on the validation set")
            fig.tight_layout()
            R.figure(fig, "mode_convergence", "Validation projection error against the number of modes; dashed line: modes kept.")

    # ---------------------------------------------------------------- 3b greedy
    if greedy_data and greedy_data.get("history"):
        g = greedy_data
        hist = g["history"]
        stop = {"target": "the worst estimate reached the target", "floor": "the estimate reached the full model's own residual floor",
                "captured": "the new full-model solution was already in the basis (the ROM is exact; the estimate is round-off)",
                "limit": "the iteration limit was reached"}.get(g.get("stop_reason"), str(g.get("stop_reason", "")))
        R.section("Residual greedy", f"{g.get('n_fom_solves')} full-model solves picked where the residual-based error indicator "
                  f"({g.get('estimate_norm') or g.get('inner', 'h1')} norm) was worst over {g.get('n_candidates')} candidates; {g.get('n_modes')} modes. "
                  f"Stopped because {stop}.")
        R.table(["", ""], [r for r in [["Target", g.get("tol")], ["Converged", "yes" if g.get("converged") else "no"],
                                       ["Stop reason", g.get("stop_reason")], ["Residual floor of the full model", g.get("floor")],
                                       ["Full-model solves", g.get("n_fom_solves")], ["Modes", g.get("n_modes")]] if r[1] is not None],
                "Greedy")
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        it = [r["iteration"] for r in hist]
        ax.semilogy(it, [max(r["max_indicator"], 1e-16) if r.get("max_indicator") is not None and np.isfinite(r["max_indicator"]) else np.nan
                         for r in hist], "o-", ms=4, color=C_TEST, mec="white", mew=0.6, label="worst candidate")
        med = [r.get("median_indicator") for r in hist]
        if any(m is not None for m in med):
            ax.semilogy(it, [max(m, 1e-16) if m is not None else np.nan for m in med], "s-", ms=3.5, color=C_TRAIN, mec="white", mew=0.5,
                        label="median candidate")
        if g.get("tol"):
            ax.axhline(float(g["tol"]), color=MUTED, ls=":", lw=1)
            ax.annotate("target", (it[-1], float(g["tol"])), color=MUTED, fontsize=7.5, ha="right", va="bottom")
        ax.set_xlabel("iteration")
        ax.set_ylabel("error indicator")
        ax.set_title("Greedy error indicator")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
        fig.tight_layout()
        R.figure(fig, "greedy", f"Residual error indicator over the candidate pool at each greedy iteration; dotted: target. Stop reason: {stop}.")
        eff = [t for t in (g.get("test") or []) if isinstance(t, dict)]
        if eff:
            R.table(["test run", "true rel. error (estimate's norm)", "estimate", "effectivity"],
                    [[j + 1, t.get("true_rel_error_x"), t.get("estimate"), t.get("effectivity") if t.get("effectivity") is not None else "round-off"]
                     for j, t in enumerate(eff)],
                    "Indicator on the test runs (effectivity = estimate / true error, fractions)")

    # ---------------------------------------------------------------- 4 accuracy
    eig_summary = None
    if not galerkin:
        R.section("Accuracy on the test runs", "The Galerkin ROM was not evaluated on the test runs (Results > Evaluate ROM); "
                  "the hyper-reduced ROM results are below.")
    else:
        R.section("Accuracy on the test runs", f"Galerkin ROM with {rom.get('n_sel')} modes against the full model on {err.size} held-out runs. "
                  "Relative error: relative L2 error of each test run (%); speed-up: t_full / t_ROM of each test run.")
    if err.size:
        if not valid_err.all():
            R.text(f"Relative error is unavailable for {int((~valid_err).sum())} test run(s).")
        nanstat = lambda f, a: float(f(a[np.isfinite(a)])) if np.isfinite(a).any() else np.nan
        R.table(["Statistic over test runs", "relative error (%)", "speed-up"],
                [["mean", nanstat(np.mean, err), nanstat(np.mean, spd)],
                 ["median", nanstat(np.median, err), nanstat(np.median, spd)],
                 ["max", nanstat(np.max, err), nanstat(np.max, spd)],
                 ["min", nanstat(np.min, err), nanstat(np.min, spd)]],
                "Per test run (headline: mean and max error, median speed-up)")
    if galerkin:
        und, met_rows = _metric_rows(rom.get("metrics") or {}, transient)
        R.table(["Metric", "Value"], met_rows, "scikit-rom error metrics (all test runs pooled)")
        if und:
            R.table(["Metric", "Why it is undefined"], [[k, w] for k, w in und.items()], "Undefined metrics")
    if err.size:
        fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5))
        ax = axs[0]
        _lollipop(ax, err, C_TEST)
        ax.set_xlabel("test run")
        ax.set_ylabel("relative L2 error (%)")
        ax.set_title("ROM error per test run")
        ax = axs[1]
        if spd.size:
            x = np.arange(1, spd.size + 1)
            cols = [C_ACC] * spd.size
            if setup_first:
                cols[0] = "#a9d3bb"
            ax.bar(x, spd, color=cols, width=0.72)
            ax.set_yscale("log") if spd.max() > 20 * max(spd.min(), 1e-12) else None
            ax.axhline(1, color=FAINT, ls=":", lw=1)
            m = float(np.median(spd))
            ax.axhline(m, color=C_ACC, ls=(0, (4, 3)), lw=0.9)
            _note(ax, f"median {_times(m)} (dashed)" + ("   ·   run 1 includes the one-off setup" if setup_first else ""))
            ax.set_xlim(0.3, spd.size + 0.7)
            ax.set_xticks(x if spd.size <= 20 else x[::max(1, spd.size // 10)])
            ax.set_xlabel("test run")
            ax.set_ylabel("t_full / t_ROM")
            ax.set_title("Speed-up")
        fig.tight_layout()
        R.figure(fig, "error_speedup", "Relative error and speed-up of the ROM on each test run; dashed lines: medians."
                 + (" The first ROM solve also projects the operators once, so it is slower (light bar)." if setup_first else ""))
        if Pte.size and measured_err.size:
            npar = Pte.shape[1]
            ncol = min(npar, 3)
            nrow = int(np.ceil(npar / ncol))
            fig, axs = plt.subplots(nrow, ncol, figsize=(min(3.8 * ncol, 11.5), 3.1 * nrow), squeeze=False)
            Ptr = np.asarray(fom["params"], float).reshape(int(fom["n_samples"]), -1)[tr] if (fom and tr.any()) else None
            for j in range(nrow * ncol):
                ax = axs[j // ncol, j % ncol]
                if j >= npar:
                    ax.axis("off")
                    continue
                ax.plot(Pte[valid_err, j], np.maximum(measured_err, 1e-16), "o", color=C_TEST, ms=6, mec="white", mew=0.8, zorder=3)
                ax.set_yscale("log")
                lo_, hi_ = np.log10(max(measured_err.min(), 1e-16)), np.log10(max(measured_err.max(), 1e-16))
                span = max(hi_ - lo_, 1.0)
                ax.set_ylim(10 ** (lo_ - 0.35 * span), 10 ** (hi_ + 0.35 * span))
                if Ptr is not None:
                    ax.plot(Ptr[:, j], np.zeros(len(Ptr)), "|", color=C_TRAIN, ms=10, mew=1.4, transform=ax.get_xaxis_transform(), clip_on=False)
                pname = pn[j] if j < len(pn) else f"mu{j + 1}"
                ax.set_xlabel(pname)
                ax.set_ylabel("error (%)" if j % ncol == 0 else "")
                ax.set_title(f"Error against {pname}")
            fig.tight_layout()
            R.figure(fig, "error_vs_parameter", "ROM error of each test run against each parameter; ticks on the axis mark the training samples.")
        steps = 100.0 * np.asarray(rom.get("error_steps") or [], float)      # stored as fractions
        if steps.ndim == 2 and steps.size:
            steps = np.where(np.isfinite(steps), steps, np.nan)
            fig, ax = plt.subplots(figsize=(7.5, 3.4))
            n = np.arange(steps.shape[1])
            for r in steps:
                ax.semilogy(n, np.maximum(r, 1e-16), color=C_TEST, lw=0.7, alpha=0.18)
            lo, mid, hi = (np.nanpercentile(np.maximum(steps, 1e-16), q, axis=0) for q in (10, 50, 90))
            ax.fill_between(n, lo, hi, color=C_TEST_SOFT, lw=0, label="10–90 % of test runs")
            ax.semilogy(n, mid, color=C_TEST, lw=1.8, label="median")
            ax.set_xlabel("time step")
            ax.set_ylabel("relative L2 error (%)")
            ax.set_xlim(n[0], n[-1])
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.set_title("Error over time")
            ax.legend(loc="lower right")
            fig.tight_layout()
            R.figure(fig, "error_time", "Relative L2 error of the ROM at each time step (%): median and 10–90 % band over the test runs; faint lines: single runs.")
        ev, ef = np.asarray(rom.get("eigenvalues_rom") or [], float), np.asarray(rom.get("eigenvalues_fom_test") or [], float)
        if ev.size and ef.size and ev.shape == ef.shape:
            # eigenvalue relative error of each test run: the worst of its computed eigenvalues, in %
            e2, f2 = ev.reshape(len(ev), -1), ef.reshape(len(ef), -1)
            import warnings
            with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)              # a run with no usable eigenvalue: NaN
                eig_err = 100.0 * np.nanmax(np.where(f2 != 0, np.abs(e2 - f2) / np.abs(f2), np.nan), axis=1)
            fin = eig_err[np.isfinite(eig_err)]
            if fin.size:
                eig_summary = float(fin.mean())
                R.table(["Statistic over test runs", "eigenvalue relative error (%)"],
                        [["mean", float(fin.mean())], ["max", float(fin.max())]],
                        f"Eigenvalues: |λ_ROM − λ_FOM| / |λ_FOM|, worst of the {f2.shape[1]} computed eigenvalue(s) per test run")
            fig, ax = plt.subplots(figsize=(4.4, 4.2))
            lim = [min(ef.min(), ev.min()), max(ef.max(), ev.max())]
            ax.plot(lim, lim, color=FAINT, lw=1, ls=(0, (4, 3)))
            positive = bool((ef > 0).all() and (ev > 0).all())   # a log axis would silently drop the others
            ax.plot(ef.ravel(), ev.ravel(), "o", color=C_TRAIN, ms=6, mec="white", mew=0.8)
            if positive:
                ax.set_xscale("log")
                ax.set_yscale("log")
            ax.grid(True, axis="both")
            ax.set_xlabel("full model")
            ax.set_ylabel("ROM")
            ax.set_title("Eigenvalues: parity")
            fig.tight_layout()
            R.figure(fig, "eigen_parity", "ROM eigenvalues against the full model on the test runs"
                     + ("." if positive else f" (linear axes: {int((ef <= 0).sum() + (ev <= 0).sum())} value(s) are not positive)."))

    # ---------------------------------------------------------------- 5 fields
    # the runs are picked by the Galerkin ROM error, or by the hyper-ROM error when only that was evaluated
    f_err = err if galerkin else np.asarray(hyper.get("rom_error_percent") or [], float)
    f_steps = 100.0 * np.asarray((rom if galerkin else hyper).get("error_steps") or [], float)
    f_valid = np.isfinite(f_err)
    f_model = "ROM" if galerkin else "hyper-ROM"
    if fields and f_valid.any():
        try:
            from skrom.studio import render
            f_basis = render._domain()["basis"]
            dim = int(f_basis.mesh.p.shape[0])
            R.section("Fields: full model, ROM and error", ("Line plots" if dim == 1 else "PyVista views") +
                      f" of the test runs with the largest and the smallest {f_model} error"
                      + (", each at the time step where its error peaks." if f_steps.ndim == 2 else "."))
            indices = np.flatnonzero(f_valid)
            largest = indices[f_err[f_valid].argmax()]
            picks = [largest] + ([indices[f_err[f_valid].argmin()]] if indices.size > 1 and n_fields > 1 else [])
            panels = None if galerkin else ["fom", "hyper", "herr"]
            for i in dict.fromkeys(picks):
                view = {"sample": int(i), "hyper": bool(hyper)}
                if panels:
                    view["panels"] = panels
                when = ""
                if f_steps.ndim == 2 and i < len(f_steps) and np.isfinite(f_steps[i]).any():
                    step = int(np.nanargmax(f_steps[i]))
                    view["time"] = step
                    tv = np.asarray(times_def, float).ravel() if times_def is not None else np.zeros(0)
                    t_txt = f"t = {_fmt(float(tv[step]))}, step {step} of {f_steps.shape[1] - 1}" if tv.size == f_steps.shape[1] \
                        else f"time step {step} of {f_steps.shape[1] - 1}"
                    when = f" Shown at {t_txt}, where this run's error peaks ({_fmt(float(f_steps[i, step]))} % at that step)."
                buf = io.BytesIO()
                if dim == 1:
                    lf = _line_fields(plt, render, view, f_basis)
                    lf.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
                    plt.close(lf)
                else:
                    pl = render.plot_side(view, window=(1500, 500))
                    img = pl.screenshot(return_img=True)
                    pl.close()
                    import matplotlib.image as mpimg
                    mpimg.imsave(buf, img, format="png")
                mu = ", ".join(f"{pn[j]} = {_fmt(float(x))}" for j, x in enumerate(Pte[i])) if Pte.size else ""
                tag = "largest" if i == largest else "smallest"
                over = " over the whole run" if when else ""
                R.image(buf.getvalue(), f"fields_test{i + 1}",
                        f"Test run {i + 1} ({mu}), the {tag} {f_model} error: {_fmt(float(f_err[i]))} %{over} (relative L2).{when}")
        except Exception as exc:          # PyVista missing or no display: the rest of the report still stands
            R.text(f"Field pictures were skipped: {type(exc).__name__}: {exc}")

    # ---------------------------------------------------------------- 6 derived quantities
    if derived and derived.get("quantities"):
        R.section("Derived quantities", "Quantities computed from the full-model and the ROM solutions by the study's derived-quantity "
                  "function, and their difference on the test runs.")
        R.table(["Quantity", "kind", "mean rel. error (%)", "max rel. error (%)"],
                [[q["name"], q.get("kind", ""), float(q["mean_rel_error_pct"]), float(q["max_rel_error_pct"])] for q in derived["quantities"]])
        for q in derived["quantities"]:
            if q.get("kind") == "scalar":
                f_, r_ = np.asarray(q["fom"], float), np.asarray(q["rom"], float)
                fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1, 1.4]})
                _parity(axs[0], f_, r_, q["name"])
                ax = axs[1]
                _lollipop(ax, q["rel_error_pct"], C_TEST)
                ax.set_xlabel("test run")
                ax.set_ylabel("relative error (%)")
                ax.set_title(f"{q['name']}: error per test run")
            else:
                fig, ax = plt.subplots(figsize=(6.5, 3.3))
                _lollipop(ax, q["rel_error_pct"], C_TEST)
                ax.set_xlabel("test run")
                ax.set_ylabel("relative L2 error (%)")
                ax.set_title(f"{q['name']}: field error per test run")
            fig.tight_layout()
            R.figure(fig, "derived_" + "".join(c if c.isalnum() else "_" for c in q["name"]), f"{q['name']}: full model against ROM on the test runs.")

    # ---------------------------------------------------------------- 7 hyper-reduction
    if hyper:
        hm = str(hyper.get("method", "")).lower()
        md = hyper.get("metadata") or {}
        R.section("Hyper-reduction", f"{hm.upper()} on top of the Galerkin ROM"
                  + ("." if galerkin else "; the Galerkin ROM itself was not evaluated on the test runs."))
        he = np.asarray(hyper.get("rom_error_percent") or hyper.get("errors") or [], float)
        hs = np.asarray(hyper.get("speed_up") or [], float)
        n_act, n_el = hyper.get("n_active_elements"), hyper.get("n_elements")
        of = lambda a, b: f"{_fmt(a)} of {_fmt(b)}" if b is not None else a
        sc = []
        if "sampled_facets" in md:                        # boundary cubature: the sample is a set of facets / surface points
            sc += [["sampled boundary facets", of(md["sampled_facets"], md.get("total_facets"))],
                   ["sampled surface quadrature points", of(md.get("sampled_quadrature_points"), md.get("total_quadrature_points"))],
                   ["volume cells touching the sampled facets (drawn in the view)", of(n_act, n_el)]]
        elif n_act is not None:
            sc.append(["elements with a nonzero cubature weight" if hm in ("ecsw", "ecm") else "elements needed at the sampled dofs",
                       of(n_act, n_el)])
        fin_he, fin_hs = he[np.isfinite(he)], hs[np.isfinite(hs)]
        if fin_he.size:
            sc += [["mean relative error over test runs (%)", float(fin_he.mean())], ["max relative error over test runs (%)", float(fin_he.max())]]
        if fin_hs.size:
            sc.append(["median speed-up over test runs (t_full / t_hyper-ROM)", _times(np.median(fin_hs))])
        sc += [[lab, float(hyper[k])] for k, lab in (("train_seconds", "training time (s)"), ("evaluation_seconds", "evaluation time (s)"))
               if isinstance(hyper.get(k), (int, float))]
        R.table(["", "value"], [r for r in sc if r[1] is not None])
        if he.size and not galerkin:
            fig, ax = plt.subplots(figsize=(6.5, 3.3))
            _lollipop(ax, he, C_VAL)
            ax.set_xlabel("test run")
            ax.set_ylabel("relative L2 error (%)")
            ax.set_title("Hyper-ROM error per test run")
            fig.tight_layout()
            R.figure(fig, "hyper_error", "Relative error of the hyper-reduced ROM on each test run.")
        if he.size and he.size == err.size:
            fig, ax = plt.subplots(figsize=(7.5, 3.4))
            x = np.arange(1, err.size + 1)
            ax.bar(x - 0.19, np.maximum(err, 1e-16), 0.36, color=C_TRAIN, label="Galerkin ROM")
            ax.bar(x + 0.19, np.maximum(he, 1e-16), 0.36, color=C_VAL, label="hyper-ROM")
            ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xlabel("test run")
            ax.set_ylabel("error (%)")
            ax.set_title("ROM and hyper-ROM error")
            ax.legend(loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
            fig.tight_layout()
            R.figure(fig, "hyper_error", "Error of the Galerkin ROM and of the hyper-reduced ROM on each test run.")

    # ---------------------------------------------------------------- 8 more studies
    if learn and learn.get("rows"):
        R.section("Learning curve")
        rws = learn["rows"]
        fig, ax = plt.subplots(figsize=(6.5, 3.3))
        ax.semilogy([r["n_train"] for r in rws], [max(r["val_mean_pct"], 1e-16) for r in rws], "o-", color=C_VAL, mec="white", mew=0.6)
        ax.set_xlabel("training runs")
        ax.set_ylabel("validation error (%)")
        ax.set_title("Learning curve")
        fig.tight_layout()
        R.figure(fig, "learning_curve", "Validation projection error as the training set grows (skrom.workflow.learning_curve).")
    if sweep_data and sweep_data.get("rows"):
        sw = sweep_data
        k = int(sw["index"])
        pk = pn[k] if k < len(pn) else f"mu{k + 1}"
        method = sw.get("method", "none")
        model_name = "Galerkin" if method == "none" else method.upper()
        R.section("Parameter sweep", f"{model_name} ROM along {pk} with the other parameters fixed.")
        rws = sw["rows"]
        fig, ax = plt.subplots(figsize=(7.5, 3.4))
        xs = [r["x"] for r in rws]
        ax.axvspan(sw.get("train_lo", xs[0]), sw.get("train_hi", xs[-1]), color=C_TRAIN_SOFT, alpha=0.6, lw=0, label="training range")
        n_modes = int((rom or {}).get("n_sel") or (basis or {}).get("n_sel") or 0)
        series = (("rel_error_pct", "measured error (%)", C_TEST), ("rel_bound_pct", "residual bound estimate (%)", C_TRAIN),
                  ("indicator", f"hierarchical indicator (%): error estimate of the {n_modes - 1}-mode ROM" if n_modes > 1
                   else "hierarchical indicator (%): error estimate of the (n−1)-mode ROM", C_VAL))
        show_time = not any(r.get(key) is not None and np.isfinite(r[key]) for r in rws for key, _, _ in series)
        if show_time:
            series = (("rom_seconds", "ROM solve time", C_TEST),)
        for key, lab, c in series:
            ys = [r.get(key) for r in rws]
            if any(y is not None and np.isfinite(y) for y in ys):
                ax.semilogy(xs, [max(y, 1e-16) if y is not None else np.nan for y in ys], "o-", ms=4, color=c, mec="white", mew=0.6, label=lab)
        ax.set_xlabel(pk)
        ax.set_ylabel("solve time (s)" if show_time else "error (%)")
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
        ax.set_title(f"Sweep along {pk}")
        fig.tight_layout()
        R.figure(fig, "sweep", "Shading marks the training range. The hierarchical indicator is the relative difference between the "
                 "n-mode and the (n−1)-mode ROM solutions, so it estimates the error of the (n−1)-mode ROM."
                 + (" Each solve is a single cold call; the first can include operator setup." if show_time else ""))
    if compare and compare.get("rows"):
        runs = ((lineage.load("rom_results") or {}).get("runs") or {})

        def median_speedup(r):                          # rows stored before median_speedup was recorded
            if r.get("median_speedup") is not None:
                return r["median_speedup"]
            s = np.asarray((runs.get(r["name"]) or {}).get("speedups") or [], float)
            return float(np.median(s)) if s.size and np.isfinite(s).all() else None
        R.section("Method comparison", "Every ROM configuration evaluated on this dataset: mean and max of the per-test-run "
                  "relative errors, and the median of the per-test-run speed-ups.")
        R.table(["Configuration", "mean error (%)", "max error (%)", "median speed-up vs. stored full model", "rank"],
                [[r["name"], *(v if v is not None else "—" for v in
                               (r.get("mean_error_pct"), r.get("max_error_pct"), median_speedup(r), r.get("rank")))] for r in compare["rows"]])
    if query:
        q_labels = {"speedup": "single-call speed-up, includes setup (t_full / t_ROM)", "rom_seconds": "ROM solve time, single call incl. setup (s)",
                    "rom_s": "ROM time used for the speed-up (s)", "fom_s": "full-model solve time (s)",
                    "rel_error_pct": "relative L2 error vs. full model (%)", "rel_bound_pct": "residual bound estimate (%)",
                    "indicator": "hierarchical indicator (%): error estimate of the (n−1)-mode ROM"}
        R.section("Online query", "One ROM solve at the queried parameters, timed as a single cold call (setup included), so its "
                  "speed-up is not comparable with the warm per-test-run speed-up of the Results. "
                  "The residual bound estimate uses a numerical stability constant.")
        R.table(["", "value"], [["mu", ", ".join(_fmt(float(x)) for x in np.atleast_1d(query.get("mu", [])))]] +
                [[q_labels.get(k, k), v] for k, v in query.items() if isinstance(v, (int, float)) and not isinstance(v, bool)])

    # summary cards: (label, value, subtitle, colour class); the same definitions as the tables above
    cards = [("Modes", str((rom or {}).get("n_sel") or (basis or {}).get("n_sel") or ""), "reduced basis", "")]
    if err.size and valid_err.all():
        cards += [("Mean error", f"{err.mean():.3g} %", "mean of per-test-run relative L2", ""),
                  ("Max error", f"{err.max():.3g} %", f"over {err.size} test runs", "")]
    if spd.size:
        cards.append(("Speed-up", _times(np.median(spd)), "median over test runs", "ok" if np.median(spd) > 1 else "bad"))
    if not galerkin and hyper:
        he_c, hs_c = np.asarray(hyper.get("rom_error_percent") or [], float), np.asarray(hyper.get("speed_up") or [], float)
        if he_c.size and np.isfinite(he_c).all():
            cards += [("Hyper-ROM mean error", f"{he_c.mean():.3g} %", "mean of per-test-run relative L2", ""),
                      ("Hyper-ROM max error", f"{he_c.max():.3g} %", f"over {he_c.size} test runs", "")]
        if hs_c.size and np.isfinite(hs_c).all():
            cards.append(("Hyper-ROM speed-up", _times(np.median(hs_c)), "median over test runs", "ok" if np.median(hs_c) > 1 else "bad"))
    if eig_summary is not None:
        cards.append(("Eigenvalue error", f"{eig_summary:.3g} %", "mean over test runs", ""))
    if rec:
        cards.append(("Dofs", _fmt(rec.get("n_dofs")), (rec or {}).get("element", "") or "full model", "plain"))
    done = (rom or hyper).get("finished")
    meta = [f"problem_{name}", (rec or {}).get("category", ""), f"{'ROM' if galerkin else 'hyper-ROM'} evaluated {done}" if done else ""]
    meta = [m for m in meta if m]
    files = [R.write_html(cards, meta)]
    try:
        files.append(R.write_pdf(cards, meta))
    except Exception as exc:
        print(f"[studio] report.pdf not written: {type(exc).__name__}: {exc}")
    for f, _, _ in R.figs:
        if hasattr(f, "savefig"):
            plt.close(f)
    return [str(f) for f in files] + sorted(str(f) for f in R.fig_dir.glob("*.png"))
