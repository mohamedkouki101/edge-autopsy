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
