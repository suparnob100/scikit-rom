"""Experiment log, configuration search, method comparison and report export.

TL;DR
-----
``compare_results`` ranks every result stored with ``cache_rom_result``.
``ExperimentLog`` appends one JSON line per run to ``ROM_data``.
``RomSearch`` scores configurations on validation data and evaluates only
the best one on the test set. ``register_metric`` adds derived values to the
standard metrics, and ``export_report`` writes them to HTML, CSV, JSON or
Markdown.
"""

from __future__ import annotations

import csv
import datetime as _dt
import html
import itertools
import json
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------ helpers


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else {"mean": float(x.mean()), "max": float(x.max()), "size": int(x.size)}
    if isinstance(x, np.generic):
        return x.item()
    return x


def flatten_metrics(metrics, prefix=""):
    """Scalar rows ``(name, value)`` from a metrics dict.

    Arrays (per-sample or per-time values) become ``mean`` and ``max``
    entries; nested dicts such as ``quantiles`` are prefixed.
    """
    rows = []
    for k, v in metrics.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            rows += flatten_metrics(v, key + ".")
        elif np.ndim(v) == 0:
            try:
                rows.append((key, float(v)))
            except (TypeError, ValueError):
                rows.append((key, v))
        else:
            a = np.asarray(v, dtype=float)
            rows += [(key + ".mean", float(a.mean())), (key + ".max", float(a.max()))]
    return rows


# ------------------------------------------------------------------ comparison


def compare_results(source, *, sort_by="mean_error_pct"):
    """Rank results stored by ``cache_rom_result``.

    Parameters
    ----------
    source : object with ``rom_results`` or the dict itself
    sort_by : str
        Column to sort on (ascending), for example ``"max_error_pct"`` or
        ``"-median_speedup"`` for descending speed-up.

    Notes
    -----
    Errors are the mean and max of the per-run relative errors (in %, as stored);
    the headline speed-up is the median of the per-run speed-ups.
    """
    reg = getattr(source, "rom_results", source) or {}
    rows = []
    for name, r in reg.items():
        e, s = (np.asarray(r.get(k), dtype=float).ravel() for k in ("relative_errors", "speedups"))
        have_errors = e.size and np.isfinite(e).all()
        have_speed = s.size and np.isfinite(s).all()
        rows.append({
            "name": name,
            "n_samples": int(len(r["solutions"])),
            "mean_error_pct": float(e.mean()) if have_errors else np.nan,
            "max_error_pct": float(e.max()) if have_errors else np.nan,
            "median_speedup": float(np.median(s)) if have_speed else np.nan,   # the headline speed-up
            "mean_speedup": float(s.mean()) if have_speed else np.nan,          # kept for existing readers
            "min_speedup": float(s.min()) if have_speed else np.nan,
        })
    key, desc = sort_by.lstrip("-"), sort_by.startswith("-")
    rows.sort(key=lambda r: (np.isnan(r[key]), -r[key] if desc else r[key]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i if np.isfinite(r[key]) else None
    return rows


def format_table(rows, columns=None, floatfmt="{:.4g}"):
    """Plain-text table for printing in a notebook or terminal."""
    if not rows:
        return "(no rows)"
    cols = columns or list(rows[0])
    cell = lambda v: floatfmt.format(v) if isinstance(v, float) else str(v)
    body = [[cell(r.get(c, "")) for c in cols] for r in rows]
    w = [max(len(c), *(len(b[i]) for b in body)) for i, c in enumerate(cols)]
    line = lambda xs: "  ".join(x.ljust(w[i]) for i, x in enumerate(xs))
    return "\n".join([line(cols), line(["-" * x for x in w])] + [line(b) for b in body])


# ------------------------------------------------------------------ custom metrics

_METRICS = {}


def register_metric(name, func=None):
    """Register ``func(u, u_rom) -> float`` as a derived metric (decorator-friendly)."""

    def deco(f):
        _METRICS[name] = f
        return f

    return deco(func) if func is not None else deco


def unregister_metric(name):
    _METRICS.pop(name, None)


def evaluate_metrics(u, u_rom, base=None):
    """Return ``base`` (for example ``compute_rom_error_metrics_flat``) plus registered metrics."""
    out = dict(base or {})
    for name, f in _METRICS.items():
        out[name] = f(np.asarray(u), np.asarray(u_rom))
    return out


# ------------------------------------------------------------------ experiment log


class ExperimentLog:
    """Append-only run log, one JSON object per line.

    Default location is ``ROM_data/experiments.jsonl`` in the problem folder,
    next to the data it describes.
    """

    def __init__(self, path="ROM_data/experiments.jsonl"):
        self.path = Path(path)

    def log(self, name, config=None, metrics=None, *, split=None, stage="validation", note=""):
        rec = {
            "time": _dt.datetime.now().isoformat(timespec="seconds"),
            "name": str(name),
            "stage": stage,
            "config": _jsonable(config or {}),
            "metrics": _jsonable(metrics or {}),
        }
        if split is not None:
            rec["split"] = split.counts if hasattr(split, "counts") else _jsonable(split)
        if note:
            rec["note"] = note
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        return rec

    def records(self):
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def table(self, metric="val_mean_pct"):
        rows = []
        for r in self.records():
            row = {"time": r["time"], "name": r["name"], "stage": r["stage"]}
            row.update({f"cfg.{k}": v for k, v in r["config"].items()})
            m = r["metrics"].get(metric)
            row[metric] = float(m) if isinstance(m, (int, float)) else m
            rows.append(row)
        return rows


# ------------------------------------------------------------------ search


class RomSearch:
    """Grid search over ROM settings, scored on validation data.

    Parameters
    ----------
    evaluate : callable(config: dict) -> dict
        Must return at least ``score_key`` (lower is better), computed on the
        validation set only.
    grid : dict of name -> list
        Every combination is evaluated.
    score_key : str
    log : ExperimentLog, optional
    """

    def __init__(self, evaluate, grid, *, score_key="val_mean_pct", log=None, name="search"):
        self.evaluate, self.grid, self.score_key, self.log, self.name = evaluate, dict(grid), score_key, log, name
        self.results = []
        self.test_result = None

    def run(self, verbose=True):
        keys = list(self.grid)
        for values in itertools.product(*(self.grid[k] for k in keys)):
            cfg = dict(zip(keys, values))
            m = dict(self.evaluate(cfg))
            if self.score_key not in m:
                raise KeyError(f"evaluate() must return {self.score_key!r}")
            self.results.append({"config": cfg, "metrics": m})
            if self.log is not None:
                self.log.log(self.name, cfg, m, stage="validation")
            if verbose:
                print(f"{cfg} -> {self.score_key} = {m[self.score_key]:.4g}")
        self.results.sort(key=lambda r: self._rank(r["metrics"][self.score_key]))
        return self

    @staticmethod
    def _rank(score):
        """Sort key: finite scores first, lowest first; a NaN or infinite score is a failed run."""
        score = float(score)
        return (not np.isfinite(score), score if np.isfinite(score) else 0.0)

    @property
    def best(self):
        if not self.results:
            raise RuntimeError("call run() first")
        if not np.isfinite(float(self.results[0]["metrics"][self.score_key])):
            raise RuntimeError(f"no configuration has a finite {self.score_key!r}")
        return self.results[0]

    def rows(self):
        return [{**r["config"], self.score_key: float(r["metrics"][self.score_key]), "rank": i}
                for i, r in enumerate(self.results, 1)]

    def promote(self, test_evaluate, *, force=False):
        """Evaluate the best configuration on the test set, once.

        A second call raises unless ``force=True``: re-testing after looking
        at test error turns the test set into a second validation set.
        """
        if self.test_result is not None and not force:
            raise RuntimeError("the test set was already used for this search; pass force=True to override")
        cfg = self.best["config"]
        m = dict(test_evaluate(cfg))
        self.test_result = {"config": cfg, "metrics": m}
        if self.log is not None:
            self.log.log(self.name, cfg, m, stage="test", note="promoted best validation configuration")
        return self.test_result


# ------------------------------------------------------------------ report export


def export_report(metrics, path, *, name="ROM Accuracy Report", extra=None, split=None):
    """Write metrics to ``.html``, ``.csv``, ``.json`` or ``.md`` (by suffix).

    ``metrics`` is the dict from ``compute_rom_error_metrics_flat`` (flat or
    transient); ``extra`` adds rows such as speed-up; ``split`` adds the
    train / validation / test sentence.
    """
    path = Path(path)
    rows = flatten_metrics(metrics) + flatten_metrics(extra or {})
    path.parent.mkdir(parents=True, exist_ok=True)
    note = split.summary() if hasattr(split, "summary") else (split or "")
    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else str(v)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["metric", "value"])
            w.writerows((k, fmt(v)) for k, v in rows)
    elif suffix == ".json":
        path.write_text(json.dumps({"name": name, "split": note, "metrics": dict(rows)}, indent=2), encoding="utf-8")
    elif suffix == ".md":
        lines = [f"# {name}", "", note, "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {fmt(v)} |" for k, v in rows]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif suffix in (".html", ".htm"):
        body = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(fmt(v))}</td></tr>" for k, v in rows)
        path.write_text(
            "<!doctype html><meta charset='utf-8'><title>{0}</title>"
            "<style>body{{font:14px system-ui,sans-serif;margin:24px;color:#1f2328}}"
            "table{{border-collapse:collapse}}td,th{{border:1px solid #d0d7de;padding:4px 10px;text-align:left}}"
            "td:last-child{{font-family:Consolas,monospace;text-align:right}}</style>"
            "<h1>{0}</h1><p>{1}</p><table><tr><th>Metric</th><th>Value</th></tr>{2}</table>".format(
                html.escape(name), html.escape(note), body),
            encoding="utf-8",
        )
    else:
        raise ValueError("path must end in .html, .csv, .json or .md")
    return path


__all__ = [
    "ExperimentLog",
    "RomSearch",
    "compare_results",
    "evaluate_metrics",
    "export_report",
    "flatten_metrics",
    "format_table",
    "register_metric",
    "unregister_metric",
]
