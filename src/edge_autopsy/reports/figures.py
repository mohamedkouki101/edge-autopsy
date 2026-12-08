"""Report figures (PLAN §10). F5: leak-lab bars.

Style (dataviz skill defaults): one measure per panel (no dual axis), thin horizontal bars
from a single zero baseline, honest in a neutral gray and every leak in one accent hue (one
series per panel, so no legend), value labels at the bar tips in text ink, a hairline zero
line and no gridlines, light chart surface.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ACCENT = "#2a78d6"  # categorical slot 1 (blue)
NEUTRAL = "#b4b2ac"  # honest reference
SURFACE = "#fcfcfb"
INK, MUTED, HAIRLINE = "#2b2a27", "#898781", "#dcdad5"

PANELS = (("sharpe_net", "Net Sharpe (annualised, 10 bps)", "{:.2f}"),
          ("ic_mean", "Mean weekly rank IC", "{:.3f}"))  # fmt: skip


def _years(window: str) -> str:
    lo, hi = window.split("..")
    return f"{lo[:4]}–{hi[:4]}"


def leak_bars(table: pd.DataFrame, path: Path | str) -> plt.Figure:
    n = len(table)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * n + 1.4), facecolor=SURFACE)
    rows = table["row"].tolist()
    colors = [NEUTRAL if r.startswith("honest") else ACCENT for r in rows]
    windows = table["window"].tolist() if "window" in table else [None] * n
    labels = [
        r if w == windows[0] else f"{r} · {_years(w)}" for r, w in zip(rows, windows, strict=True)
    ]
    for ax, (col, title, fmt) in zip(axes, PANELS, strict=True):
        vals = table[col].astype(float).tolist()
        ax.set_facecolor(SURFACE)
        ax.barh(range(n), vals, height=0.5, color=colors)
        ax.set_yticks(range(n), labels)
        ax.invert_yaxis()
        ax.axvline(0, color=MUTED, linewidth=0.8)
        span = max(abs(v) for v in vals) or 1.0
        for i, v in enumerate(vals):
            pad = 0.02 * span
            ax.text(v + (pad if v >= 0 else -pad), i, fmt.format(v), va="center",
                    ha="left" if v >= 0 else "right", color=INK, fontsize=9)  # fmt: skip
        lo, hi = min(0.0, *vals), max(0.0, *vals)
        ax.set_xlim(lo - 0.18 * span * (lo < 0), hi + 0.18 * span)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(HAIRLINE)
    where = f"dev {_years(windows[0])}" if windows[0] else "dev 1980–2016"
    fig.suptitle(f"Leak lab: honest XGBoost vs each injected leak ({where} unless marked)",
                 x=0.01, ha="left", color=INK, fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    return fig


# Categorical slots 1-5 of the reference palette (dataviz references/palette.md, light mode),
# in fixed order: series k always gets slot k. Validated set as shipped; not re-run here
# (no node on this machine).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
REGIME_PANELS = (
    ("vol", "Market volatility (tercile)"),
    ("market", "Market trend (trailing 12 months)"),
    ("nber", "NBER business cycle (ex-post)"),
    ("decade", "Decade"),
)


def regime_dots(table: pd.DataFrame, path: Path | str) -> plt.Figure:
    """F6: net Sharpe by regime, a dot (estimate) and whisker (95 % CI) per strategy.

    Small multiples with one shared x scale; a hairline at 0; one legend for the strategies
    (identity is also given by the fixed vertical order inside each regime)."""
    strategies = list(dict.fromkeys(table["strategy"]))
    t = table[table["kind"].isin([k for k, _ in REGIME_PANELS])]
    lo, hi = float(t["ci_lo"].min()), float(t["ci_hi"].max())
    pad = 0.05 * (hi - lo)
    regs = {k: list(dict.fromkeys(t.loc[t["kind"] == k, "regime"])) for k, _ in REGIME_PANELS}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), facecolor=SURFACE)
    step = 0.7 / max(1, len(strategies))
    handles = []
    for ax, (kind, title) in zip(axes.ravel(), REGIME_PANELS, strict=True):
        ax.set_facecolor(SURFACE)
        ax.axvline(0, color=MUTED, linewidth=0.8, zorder=1)
        names = regs[kind]
        for i, s in enumerate(strategies):
            sub = t[(t["kind"] == kind) & (t["strategy"] == s)].set_index("regime")
            sub = sub.reindex([r for r in names if r in sub.index])
            ys = [names.index(r) + (i - (len(strategies) - 1) / 2) * step for r in sub.index]
            for y, (a, b) in zip(ys, zip(sub["ci_lo"], sub["ci_hi"], strict=True), strict=True):
                ax.plot([a, b], [y, y], color=SERIES[i], linewidth=1.5, alpha=0.55, zorder=2)
            h = ax.scatter(sub["sharpe"], ys, s=36, color=SERIES[i], zorder=3,
                           edgecolors=SURFACE, linewidths=1.0, label=s)  # fmt: skip
            if kind == REGIME_PANELS[0][0]:
                handles.append(h)
        ax.set_yticks(range(len(names)), names)
        ax.invert_yaxis()
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(HAIRLINE)
        ax.set_xlabel("Net Sharpe (annualised, 10 bps), 95 % CI", color=MUTED, fontsize=9)
    fig.legend(handles, strategies, loc="upper center", ncol=len(strategies), frameon=False,
               bbox_to_anchor=(0.5, 0.955), fontsize=9, labelcolor=INK)  # fmt: skip
    fig.suptitle("Net Sharpe by market regime, dev 1980–2016 (descriptive; regime known "
                 "at the previous close)", x=0.01, ha="left", color=INK, fontsize=12)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    return fig


def waterfall_bars(table: pd.DataFrame, path: Path | str, title: str) -> plt.Figure:
    """F1 (PREREG §10 headline): left, the Sharpe after each step for the frozen primary, the
    infeasible lag-0 reference in gray, B0's net Sharpe as a dashed reference line; right, the
    Deflated Sharpe probability on [0, 1] with the pre-registered 0.95 bar."""
    steps = table[(table["unit"] == "sharpe") & ~table["step"].str.startswith("B0")]
    b0 = float(table.loc[table["step"].str.startswith("B0"), "value"].iloc[0])
    dsr = table[table["unit"] == "probability"].iloc[0]
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(10, 3.4), facecolor=SURFACE, gridspec_kw={"width_ratios": [3, 1.2]}
    )
    vals = steps["value"].astype(float).tolist()
    colors = [NEUTRAL if "lag 0" in s else ACCENT for s in steps["step"]]
    n = len(vals)
    for a in (ax, ax2):
        a.set_facecolor(SURFACE)
        a.tick_params(colors=MUTED, labelcolor=INK, length=0)
        for s in a.spines.values():
            s.set_visible(False)
        a.spines["bottom"].set_visible(True)
        a.spines["bottom"].set_color(HAIRLINE)
    ax.barh(range(n), vals, height=0.5, color=colors)
    ax.set_yticks(range(n), steps["step"].tolist())
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.axvline(b0, color=INK, linewidth=1.0, linestyle="--")
    ax.text(b0, n - 0.45, f" B0 net {b0:.2f}", color=INK, fontsize=9, va="bottom")
    span = max([abs(v) for v in vals] + [abs(b0)]) or 1.0
    for i, v in enumerate(vals):
        pad = 0.02 * span
        ax.text(v + (pad if v >= 0 else -pad), i, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", color=INK, fontsize=9,
                bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6})  # fmt: skip
    lo = min(0.0, *vals)
    ax.set_xlim(lo - 0.2 * span * (lo < 0), max(0.0, *vals, b0) + 0.2 * span)
    ax.set_title("Sharpe (annualised) after each step", loc="left", color=INK, fontsize=11)
    p = float(dsr["value"])
    ax2.barh([0], [p], height=0.5, color=ACCENT)
    ax2.axvline(0.95, color=INK, linewidth=1.0, linestyle="--")
    ax2.text(0.95, 0.3, "0.95 bar ", color=INK, fontsize=9, va="bottom", ha="right")
    ax2.text(min(p + 0.02, 0.8), 0, f"{p:.2f}", va="center", color=INK, fontsize=9)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.4, 0.6)
    ax2.set_yticks([])
    ax2.set_xlabel(dsr["note"], color=MUTED, fontsize=9)
    ax2.set_title("Deflated Sharpe prob.", loc="left", color=INK, fontsize=11)
    fig.suptitle(f"Where the edge dies: XGBoost primary, {title}", x=0.01, ha="left",
                 color=INK, fontsize=12)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    return fig
