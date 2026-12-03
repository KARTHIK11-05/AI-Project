"""The study PDFs (D95): `python -m research.study_pdfs`.

The bake-off as two PDFs for readers outside the project, written from the saved results
only, so they always match `reports/bakeoff.md`:

- `reports/bakeoff_report.pdf`: `reports/bakeoff.md` laid out on A4 landscape pages;
- `reports/bakeoff_metrics.pdf` from `reports/bakeoff_metrics.md`: classification at each
  model's threshold (positive class: the setup reached its target, label 1; predicted
  positive: the model took the trade), the confusion matrix, threshold-free probability
  quality, and trading figures, for folds 1-4 and the holdout, with key points stated from
  the numbers.

Both say they are interim progress on the interim champion, to be rebuilt after the final
training (D50), and neither is a live track record (D80). Nothing is refitted or rescored:
the holdout rows are the ones scored once (rule 8). Same inputs, same bytes.
"""
from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

import config
from data.quality_checker import SURVIVORSHIP_NOTE
from research.harness import performance_summary
from research.report import _model_order, _universe_date, _with_trade_fields

REPORT_MD = config.REPORTS_DIR / "bakeoff.md"
METRICS_MD = config.REPORTS_DIR / "bakeoff_metrics.md"
REPORT_PDF = config.REPORTS_DIR / "bakeoff_report.pdf"
METRICS_PDF = config.REPORTS_DIR / "bakeoff_metrics.pdf"
PROGRESS_NOTE = ("Interim progress: these are the bake-off results of the interim champion. "
                 "They are rebuilt with `python -m research.study_pdfs` after the final training "
                 "(D50). Out-of-sample backtest results, not a live track record (D80).")

CLASSIFICATION_COLUMNS = ("model", "events", "base_rate", "accuracy", "precision", "recall",
                          "specificity", "f1", "balanced_accuracy", "mcc", "lift",
                          "tp", "fp", "fn", "tn", "taken")
PROBABILITY_COLUMNS = ("model", "roc_auc", "pr_auc", "pr_lift", "brier", "brier_skill", "log_loss")
TRADING_COLUMNS = ("model", "trades", "win_rate", "expectancy_r", "ci_low", "ci_high", "total_r",
                   "profit_factor", "avg_win", "avg_loss", "payoff", "sharpe", "mean_roi_pct",
                   "median_days_held", "max_drawdown_pct")


# --- the metrics ---------------------------------------------------------------------------

def _ratio(a: float, b: float) -> float:
    return a / b if b else float("nan")


def classification_table(results: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Per model, at its own threshold."""
    rows = []
    for m in models:
        r = results[results["model"] == m]
        y = r["label"].to_numpy(dtype=int) == 1
        t = r["taken"].to_numpy(dtype=bool)
        tp, fp = int((t & y).sum()), int((t & ~y).sum())
        fn, tn = int((~t & y).sum()), int((~t & ~y).sum())
        n = len(r)
        precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
        specificity = _ratio(tn, tn + fp)
        denominator = float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
        rows.append({"model": m, "events": n, "base_rate": _ratio(int(y.sum()), n),
                     "accuracy": _ratio(tp + tn, n), "precision": precision, "recall": recall,
                     "specificity": specificity,
                     "f1": _ratio(2 * precision * recall, precision + recall),
                     "balanced_accuracy": (recall + specificity) / 2,
                     "mcc": (tp * tn - fp * fn) / np.sqrt(denominator) if denominator else float("nan"),
                     "lift": _ratio(precision, _ratio(int(y.sum()), n)),
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn, "taken": tp + fp})
    return pd.DataFrame(rows, columns=list(CLASSIFICATION_COLUMNS))


def probability_table(results: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Per model, threshold-free: ROC-AUC and PR-AUC (none when one class or one score),
    Brier score and its skill over the base rate, log loss."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for m in models:
        r = results[results["model"] == m]
        y = r["label"].to_numpy(dtype=float)
        p = r["proba"].to_numpy(dtype=float)
        base = y.mean() if len(y) else float("nan")
        ranked = 0 < y.sum() < len(y) and np.unique(p).size > 1
        brier = float(np.mean((p - y) ** 2)) if len(y) else float("nan")
        eps = np.finfo(float).eps
        q = np.clip(p, eps, 1 - eps)
        rows.append({"model": m,
                     "roc_auc": float(roc_auc_score(y, p)) if ranked else float("nan"),
                     "pr_auc": float(average_precision_score(y, p)) if ranked else float("nan"),
                     "pr_lift": (float(average_precision_score(y, p)) / base) if ranked else float("nan"),
                     "brier": brier,
                     "brier_skill": 1 - brier / (base * (1 - base)) if 0 < base < 1 else float("nan"),
                     "log_loss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
                     if len(y) else float("nan")})
    return pd.DataFrame(rows, columns=list(PROBABILITY_COLUMNS))


def trading_table(results: pd.DataFrame, events: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    """Per model, its taken trades: the harness's summary (win: R above zero) plus total R,
    profit factor, average win and loss, payoff ratio and Sharpe per trade."""
    trades = _with_trade_fields(results, events)
    rows = []
    for m in models:
        t = trades[trades["model"] == m]
        if t.empty:
            rows.append({"model": m, "trades": 0})
            continue
        s = performance_summary(t).loc["overall"]
        r = t["r_multiple"].to_numpy(dtype=float)
        wins, losses = r[r > 0], r[r <= 0]
        avg_win = float(wins.mean()) if len(wins) else float("nan")
        avg_loss = float(losses.mean()) if len(losses) else float("nan")
        rows.append({"model": m, "trades": len(t), "win_rate": s["win_rate"],
                     "expectancy_r": s["expectancy_r"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                     "total_r": float(r.sum()),
                     "profit_factor": _ratio(float(wins.sum()), -float(losses.sum())),
                     "avg_win": avg_win, "avg_loss": avg_loss,
                     "payoff": _ratio(avg_win, abs(avg_loss)) if len(losses) else float("nan"),
                     "sharpe": float(r.mean() / r.std(ddof=1)) if len(r) > 1 and r.std(ddof=1) else float("nan"),
                     "mean_roi_pct": s["mean_roi_pct"], "median_days_held": s["median_days_held"],
                     "max_drawdown_pct": s["max_drawdown_pct"]})
    return pd.DataFrame(rows, columns=list(TRADING_COLUMNS))


# --- the metrics report --------------------------------------------------------------------

def _pct(v) -> str:
    return "-" if pd.isna(v) else f"{v * 100:.1f}%"


def _f(v, fmt: str) -> str:
    return "-" if pd.isna(v) else format(v, fmt)


def _x(v) -> str:
    return "-" if pd.isna(v) else f"{v:.2f}x"


def _span(rows: pd.DataFrame) -> str:
    d = pd.to_datetime(rows["signal_date"])
    return f"{d.min().date()} to {d.max().date()}"


def _section(results: pd.DataFrame, events: pd.DataFrame, models: list, scope: str) -> list:
    cls = classification_table(results, models)
    prob = probability_table(results, models)
    trade = trading_table(results, events, models)
    level = f"{config.BOOTSTRAP_LEVEL * 100:.0f}%"
    lines = [f"### {scope}: classification at each model's threshold", "",
             "Positive class: the setup hit its target before its stop (label 1). Predicted "
             "positive: the model took the trade (probability at or above its threshold, chosen "
             "on the validation slice).", "",
             "| Model | Events | Base rate | Accuracy | Precision | Recall | Specificity | F1 "
             "| Balanced acc. | MCC | Lift |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {c.model} | {c.events} | {_pct(c.base_rate)} | {_pct(c.accuracy)} | "
              f"{_pct(c.precision)} | {_pct(c.recall)} | {_pct(c.specificity)} | {_f(c.f1, '.3f')} | "
              f"{_pct(c.balanced_accuracy)} | {_f(c.mcc, '.3f')} | {_x(c.lift)} |"
              for c in cls.itertuples()]
    lines += ["", f"### {scope}: confusion matrix", "",
              "| Model | True positive | False positive | False negative | True negative | Trades taken |",
              "| --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {c.model} | {c.tp} | {c.fp} | {c.fn} | {c.tn} | {c.taken} |" for c in cls.itertuples()]
    lines += ["", f"### {scope}: probability quality (threshold-free)", "",
              "| Model | ROC-AUC | PR-AUC | PR-AUC lift over base rate | Brier score "
              "| Brier skill score | Log loss |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {p.model} | {_f(p.roc_auc, '.3f')} | {_f(p.pr_auc, '.3f')} | "
              f"{_x(p.pr_lift)} | {_f(p.brier, '.4f')} | {_f(p.brier_skill, '+.3f')} | "
              f"{_f(p.log_loss, '.4f')} |" for p in prob.itertuples()]
    lines += ["", f"### {scope}: trading performance (taken trades)", "",
              f"| Model | Trades | Win rate | Expectancy (R) | {level} interval (R) | Total R "
              "| Profit factor | Avg win / avg loss (R) | Payoff ratio | Sharpe per trade "
              "| Mean ROI | Median days | Max drawdown |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in trade.itertuples():
        if not t.trades:
            lines.append(f"| {t.model} | 0 | - | - | - | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {t.model} | {t.trades} | {_pct(t.win_rate)} | {_f(t.expectancy_r, '+.3f')} | "
            f"{_f(t.ci_low, '+.3f')} to {_f(t.ci_high, '+.3f')} | {_f(t.total_r, '+.1f')} | "
            f"{_f(t.profit_factor, '.2f')} | {_f(t.avg_win, '+.2f')} / {_f(t.avg_loss, '+.2f')} | "
            f"{_f(t.payoff, '.2f')} | {_f(t.sharpe, '.3f')} | {_f(t.mean_roi_pct, '+.2f')}% | "
            f"{_f(t.median_days_held, '.0f')} | {_f(t.max_drawdown_pct, '.1f')}% |")
    return lines + [""]


def _key_points(results, holdout, events, champion: str) -> list:
    models = _model_order(results["model"])
    cls = classification_table(results, models).set_index("model")
    prob = probability_table(results, models).set_index("model")
    trade = trading_table(results, events, models).set_index("model")
    points = []
    hold_cls = None
    if holdout is not None and not holdout.empty:
        hold_cls = classification_table(holdout, _model_order(holdout["model"])).set_index("model")
    base = cls["base_rate"].iloc[0]
    line = f"Base rate: {_pct(base)} of setups hit the target in folds 1-4"
    if hold_cls is not None:
        line += f" and {_pct(hold_cls['base_rate'].iloc[0])} on the holdout"
    points.append(line + ".")
    if champion in cls.index:
        c, p = cls.loc[champion], prob.loc[champion]
        points.append(f"{champion} (champion): precision {_pct(c['precision'])} against the "
                      f"{_pct(c['base_rate'])} base rate (lift {_x(c['lift'])}), recall "
                      f"{_pct(c['recall'])}, F1 {_f(c['f1'], '.3f')}, ROC-AUC {_f(p['roc_auc'], '.3f')}; "
                      f"it took {int(c['taken'])} of {int(c['events'])} setups.")
    if champion in trade.index and "rule_baseline" in trade.index and champion != "rule_baseline":
        a, b = trade.loc[champion], trade.loc["rule_baseline"]
        points.append(f"Trading: {champion} {_f(a['expectancy_r'], '+.3f')}R per trade (profit factor "
                      f"{_f(a['profit_factor'], '.2f')}, max drawdown {_f(a['max_drawdown_pct'], '.1f')}%) "
                      f"against the rule baseline's {_f(b['expectancy_r'], '+.3f')}R (profit factor "
                      f"{_f(b['profit_factor'], '.2f')}, max drawdown {_f(b['max_drawdown_pct'], '.1f')}%).")
    if hold_cls is not None and champion in hold_cls.index:
        h = trading_table(holdout, events, [champion]).iloc[0]
        if h["trades"]:
            clear = "the interval excludes zero" if h["ci_low"] > 0 or h["ci_high"] < 0 else \
                "the interval includes zero, so it is not statistically clear"
            points.append(f"Holdout: {champion} {_f(h['expectancy_r'], '+.3f')}R per trade over "
                          f"{h['trades']} trades, interval {_f(h['ci_low'], '+.3f')} to "
                          f"{_f(h['ci_high'], '+.3f')}; {clear}.")
    best = prob["roc_auc"].dropna()
    if not best.empty:
        points.append(f"Highest ROC-AUC on folds 1-4: {best.max():.3f} ({best.idxmax()}); 0.5 is "
                      "no better than chance, so the ranking signal is weak for every model.")
    return [f"- {p}" for p in points]


def render_metrics(results: pd.DataFrame, holdout: pd.DataFrame | None, events: pd.DataFrame, *,
                   champion: str, meta: dict, universe_date: str | None = None) -> str:
    """`reports/bakeoff_metrics.md` from the saved results; nothing refitted or rescored."""
    date = universe_date if universe_date is not None else _universe_date()
    results = results.sort_values(["model", "fold", "signal_date", "event_id"], kind="stable")
    models = _model_order(results["model"])
    lines = ["# Bake-off: technical metrics", "", PROGRESS_NOTE, "",
             f"Companion to the bake-off report (`reports/bakeoff.md`): the same saved results "
             f"(event table `{meta['event_table_hash'][:16]}`, config `{meta['config_hash'][:16]}`), "
             f"nothing refitted. Task: will the setup reach its target before its stop within "
             f"{config.LABEL_WINDOW_DAYS} trading days? Costs {config.COST_PER_SIDE_PCT:.2f}% per "
             f"side. {SURVIVORSHIP_NOTE.format(universe_date=date)}", "",
             "## Key points", ""]
    lines += _key_points(results, holdout, events, champion) + [""]
    lines += [f"## 1. Walk-forward test folds ({_span(results)})", ""]
    lines += _section(results, events, models, "Folds 1-4")
    lines += ["## 2. Holdout, scored once", ""]
    if holdout is None or holdout.empty:
        lines += ["The holdout has not been scored.", ""]
    else:
        holdout = holdout.sort_values(["model", "fold", "signal_date", "event_id"], kind="stable")
        lines += [f"Scored once with the parameters frozen before it was touched "
                  f"(`reports/holdout_run_log.md`); signals {_span(holdout)}.", ""]
        lines += _section(holdout, events, _model_order(holdout["model"]), "Holdout")
    return "\n".join(lines).rstrip("\n") + "\n"


# --- Markdown to PDF -----------------------------------------------------------------------

PAGE_W, PAGE_H = 11.69, 8.27          # A4 landscape, inches
MARGIN = 0.55
CHAR_EM = 0.6                          # glyph width of DejaVu Sans (bold headers), in ems
TEXT_PT, TABLE_PT, MIN_TABLE_PT = 8.5, 7.5, 4.2
HEADING_PT = {1: 16.0, 2: 12.0, 3: 10.0}
CELL_CAP = 48                          # widest a table column grows before its text wraps


def _plain(text: str) -> str:
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"\\\|", "|", text).strip()


def parse_markdown(text: str) -> list:
    """Blocks: ("heading", level, text), ("paragraph", text), ("bullet", text),
    ("table", rows) with the header row first and the rule row dropped."""
    blocks, para, table = [], [], []

    def flush():
        if para:
            blocks.append(("paragraph", _plain(" ".join(para))))
            para.clear()
        if table:
            blocks.append(("table", [list(r) for r in table]))
            table.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("|"):
            if para:
                blocks.append(("paragraph", _plain(" ".join(para))))
                para.clear()
            cells = [_plain(c) for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue
            table.append(cells)
            continue
        if table:
            flush()
        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            flush()
            blocks.append(("heading", len(heading.group(1)), _plain(heading.group(2))))
        elif re.match(r"^\s*[-*]\s+", line):
            flush()
            blocks.append(("bullet", _plain(re.sub(r"^\s*[-*]\s+", "", line))))
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    return blocks


def _width(chars: float, pt: float) -> float:
    return chars * CHAR_EM * pt / 72


def _wrap(text: str, pt: float, width_in: float, indent: str = "") -> list[str]:
    chars = max(10, int(width_in * 72 / (CHAR_EM * pt)))
    return textwrap.wrap(text, chars, subsequent_indent=indent, break_long_words=True) or [""]


def _table_fit(rows: list) -> tuple[list[int], float]:
    ncol = max(len(r) for r in rows)
    longest = [max((len(r[i]) if i < len(r) else 0) for r in rows) for i in range(ncol)]
    usable = PAGE_W - 2 * MARGIN
    cap = CELL_CAP
    while True:
        widths = [max(3, min(n, cap)) for n in longest]
        pt = min(TABLE_PT, usable * 72 / (CHAR_EM * (sum(widths) + 2 * ncol)))
        if pt >= MIN_TABLE_PT + 1 or cap <= 12:
            return widths, max(pt, MIN_TABLE_PT)
        cap -= 4


def layout(text: str, *, title: str) -> list[list[tuple]]:
    """Pages of drawing operations: ("text", x, y, string, size, bold) and
    ("rule", x0, x1, y) in inches from the bottom left."""
    pages, ops = [], []
    top, bottom = PAGE_H - MARGIN, MARGIN + 0.3
    usable = PAGE_W - 2 * MARGIN
    y = top

    def new_page():
        nonlocal ops, y
        if ops:
            pages.append(ops)
        ops, y = [], top

    def need(height):
        if y - height < bottom:
            new_page()

    for block in parse_markdown(text):
        kind = block[0]
        if kind == "heading":
            pt = HEADING_PT[block[1]]
            lines = _wrap(block[2], pt, usable)
            need(len(lines) * pt * 1.4 / 72 + 0.25)
            y -= 0.08 if y < top else 0
            for ln in lines:
                y -= pt * 1.4 / 72
                ops.append(("text", MARGIN, y, ln, pt, True))
            y -= 0.06
        elif kind in ("paragraph", "bullet"):
            body = ("•  " + block[1]) if kind == "bullet" else block[1]
            indent = "   " if kind == "bullet" else ""
            for ln in _wrap(body, TEXT_PT, usable, indent):
                need(TEXT_PT * 1.4 / 72)
                y -= TEXT_PT * 1.4 / 72
                ops.append(("text", MARGIN, y, ln, TEXT_PT, False))
            y -= 0.07
        elif kind == "table":
            rows = block[1]
            widths, pt = _table_fit(rows)
            xs = [MARGIN]
            for w in widths[:-1]:
                xs.append(xs[-1] + _width(w + 2, pt))
            right = xs[-1] + _width(widths[-1] + 2, pt)
            line_h = pt * 1.3 / 72

            def cells(row):
                return [textwrap.wrap(row[i] if i < len(row) else "", w, break_long_words=True) or [""]
                        for i, w in enumerate(widths)]

            header = cells(rows[0])

            def draw_row(wrapped, bold):
                nonlocal y
                height = max(len(c) for c in wrapped) * line_h
                for x, col in zip(xs, wrapped):
                    for k, ln in enumerate(col):
                        ops.append(("text", x, y - (k + 1) * line_h, ln, pt, bold))
                y -= height + 0.03

            def draw_header():
                nonlocal y
                draw_row(header, True)
                ops.append(("rule", MARGIN, right, y + 0.015))

            need(max(len(c) for c in header) * line_h * 2 + 0.1)
            draw_header()
            for row in rows[1:]:
                wrapped = cells(row)
                h = max(len(c) for c in wrapped) * line_h + 0.03
                if y - h < bottom:
                    new_page()
                    draw_header()
                draw_row(wrapped, False)
            ops.append(("rule", MARGIN, right, y + 0.015))
            y -= 0.12
    if ops or not pages:
        pages.append(ops)
    return pages


def markdown_figures(text: str, *, title: str) -> list:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pages = layout(text, title=title)
    figures = []
    for n, ops in enumerate(pages, 1):
        fig = Figure(figsize=(PAGE_W, PAGE_H))
        FigureCanvasAgg(fig)
        for op in ops:
            if op[0] == "text":
                _, x, y, s, pt, bold = op
                fig.text(x / PAGE_W, y / PAGE_H, s, fontsize=pt, fontweight="bold" if bold else "normal",
                         ha="left", va="bottom", parse_math=False, family="DejaVu Sans")
            else:
                _, x0, x1, y = op
                fig.add_artist(_rule(x0 / PAGE_W, x1 / PAGE_W, y / PAGE_H))
        fig.text(0.5, 0.025, f"{title}  ·  page {n} of {len(pages)}", fontsize=7, color="0.45",
                 ha="center", parse_math=False, family="DejaVu Sans")
        figures.append(fig)
    return figures


def _rule(x0: float, x1: float, y: float):
    from matplotlib.lines import Line2D
    return Line2D([x0, x1], [y, y], linewidth=0.5, color="0.55")


def write_markdown_pdf(text: str, path: Path, *, title: str) -> Path:
    """A PDF of a Markdown report; same text, same bytes."""
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"Title": title, "Author": config.FEATURE_STUDY_AUTHOR or "",
            "Creator": "research.study_pdfs", "Producer": "matplotlib",
            "CreationDate": None, "ModDate": None}
    with PdfPages(path, metadata=meta) as pdf:
        for fig in markdown_figures(text, title=title):
            pdf.savefig(fig)
    return path


# --- Command line --------------------------------------------------------------------------

def write_study_pdfs(*, reports_dir: Path | None = None, events: pd.DataFrame | None = None,
                     champion: str | None = None) -> list[Path]:
    """`bakeoff_metrics.md` and both PDFs from the saved results in `reports_dir`."""
    from features.events import load_event_table
    from models import registry
    from research.bakeoff import load_results

    reports = Path(reports_dir if reports_dir is not None else config.REPORTS_DIR)
    results, meta = load_results(reports / "bakeoff_results.parquet")
    holdout = (load_results(reports / "holdout_results.parquet")[0]
               if (reports / "holdout_results.parquet").exists() else None)
    events = events if events is not None else load_event_table()[0]
    champion = champion or registry.read_champion().model_name
    metrics = render_metrics(results, holdout, events, champion=champion, meta=meta)
    metrics_md = reports / METRICS_MD.name
    metrics_md.write_text(metrics, encoding="utf-8", newline="\n")
    report = (reports / REPORT_MD.name).read_text(encoding="utf-8")
    report = report.replace("# Bake-off report\n", "# Bake-off report\n\n" + PROGRESS_NOTE + "\n", 1)
    return [metrics_md,
            write_markdown_pdf(report, reports / REPORT_PDF.name, title="Bake-off report"),
            write_markdown_pdf(metrics, reports / METRICS_PDF.name, title="Bake-off: technical metrics")]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m research.study_pdfs",
                                     description="The bake-off report and its technical metrics as PDFs.")
    parser.add_argument("--reports-dir", type=Path, help=f"default: {config.REPORTS_DIR}")
    args = parser.parse_args(argv)
    for path in write_study_pdfs(reports_dir=args.reports_dir):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
