"""F5: leak-lab bar chart (PLAN §8.2 output). Two panels (net Sharpe, IC), one bar per row,
honest in neutral gray, leaks in the accent; written as a PNG."""

import matplotlib
import pandas as pd
import pytest

matplotlib.use("Agg")

from matplotlib.colors import to_hex  # noqa: E402

from edge_autopsy.reports.figures import ACCENT, NEUTRAL, leak_bars  # noqa: E402


def test_leak_bars_draws_one_bar_per_row_in_two_panels(tmp_path):
    t = pd.DataFrame(
        {
            "row": ["honest", "L1", "L2"],
            "sharpe_net": [0.45, 2.1, 0.40],
            "ic_mean": [0.03, 0.03, -0.01],
        }
    )
    out = tmp_path / "f5.png"
    fig = leak_bars(t, out)
    assert out.exists() and out.stat().st_size > 1000
    axes = fig.axes
    assert len(axes) == 2
    for ax, col in zip(axes, ("sharpe_net", "ic_mean"), strict=True):
        bars = ax.patches
        assert [round(b.get_width(), 6) for b in bars] == [round(v, 6) for v in t[col]]
        assert to_hex(bars[0].get_facecolor()) == NEUTRAL
        assert all(to_hex(b.get_facecolor()) == ACCENT for b in bars[1:])
        assert [x.get_text() for x in ax.get_yticklabels()] == ["honest", "L1", "L2"]


def test_rows_on_another_window_are_labelled_with_it(tmp_path):
    t = pd.DataFrame(
        {
            "row": ["honest", "L1", "honest (pseudo-hold-out)", "L6"],
            "window": ["1980-01-01..2016-12-31"] * 2 + ["2012-01-01..2016-12-31"] * 2,
            "sharpe_net": [0.45, 0.6, 0.63, 0.96],
            "ic_mean": [0.03, 0.04, 0.004, 0.02],
        }
    )
    fig = leak_bars(t, tmp_path / "f5.png")
    labels = [x.get_text() for x in fig.axes[0].get_yticklabels()]
    assert labels == ["honest", "L1", "honest (pseudo-hold-out) · 2012–2016", "L6 · 2012–2016"]
    assert "1980–2016" in fig.texts[0].get_text()


def test_regime_dots_draws_estimate_and_ci_per_strategy_in_one_panel_per_kind(tmp_path):
    """F6 (PLAN §8.3): small multiples (vol, market, NBER, decade), one shared x scale,
    a dot + 95 % CI whisker per strategy and regime, categorical slots in fixed order, a
    legend (>= 2 series). Named windows stay in T6 only (CIs too wide to plot)."""
    from edge_autopsy.reports.figures import SERIES, regime_dots

    rows = []
    for k, (kind, regs) in enumerate(
        {"all": ["all"], "vol": ["low", "high"], "market": ["bull", "bear"],
         "nber": ["expansion", "recession"], "decade": ["1980s"], "named": ["GFC"]}.items()
    ):  # fmt: skip
        for j, reg in enumerate(regs):
            for i, s in enumerate(["B0", "XGB"]):
                v = 0.1 * k + 0.05 * j + 0.01 * i
                rows.append({"strategy": s, "kind": kind, "regime": reg, "sharpe": v,
                             "ci_lo": v - 0.3, "ci_hi": v + 0.3})  # fmt: skip
    t = pd.DataFrame(rows)
    out = tmp_path / "f6.png"
    fig = regime_dots(t, out)
    assert out.exists() and out.stat().st_size > 1000
    axes = [a for a in fig.axes if a.get_visible()]
    assert [a.get_title(loc="left") for a in axes] == [
        "Market volatility (tercile)", "Market trend (trailing 12 months)",
        "NBER business cycle (ex-post)", "Decade",
    ]  # fmt: skip
    assert len({a.get_xlim() for a in axes}) == 1  # one shared x scale
    vol = axes[0]
    dots = [c for c in vol.collections if len(c.get_offsets()) == 2]  # one per strategy
    assert [to_hex(c.get_facecolor()[0]) for c in dots] == [SERIES[0], SERIES[1]]
    xs = sorted(float(x) for c in dots for x in c.get_offsets()[:, 0])
    assert xs == pytest.approx(sorted([0.1, 0.15, 0.11, 0.16]))
    assert [x.get_text() for x in fig.legends[0].get_texts()] == ["B0", "XGB"]


def test_waterfall_bars_put_sharpe_steps_and_the_dsr_in_separate_panels(tmp_path):
    """F1: Sharpe steps as bars with B0 as a reference line; the DSR probability in its own
    panel with the 0.95 bar (one measure per panel, no dual axis)."""
    from edge_autopsy.reports.figures import waterfall_bars

    t = pd.DataFrame({
        "step": ["gross, lag 0 (infeasible reference)", "gross, lag 1", "after 10 bps/side costs",
                 "after borrow", "DSR probability", "B0 net (benchmark)"],
        "value": [0.71, 0.66, 0.45, 0.45, 0.12, 0.52],
        "unit": ["sharpe"] * 4 + ["probability", "sharpe"],
        "note": [""] * 6,
    })  # fmt: skip
    out = tmp_path / "f1.png"
    fig = waterfall_bars(t, out, title="Hold-out 2017–2026")
    assert out.exists() and out.stat().st_size > 1000
    sh, dsr = fig.axes
    assert [round(b.get_width(), 6) for b in sh.patches] == [0.71, 0.66, 0.45, 0.45]
    assert to_hex(sh.patches[0].get_facecolor()) == NEUTRAL  # infeasible reference in gray
    assert {round(ln.get_xdata()[0], 6) for ln in sh.lines} >= {0.52}  # B0 line
    assert [round(b.get_width(), 6) for b in dsr.patches] == [0.12]
    assert dsr.get_xlim() == (0.0, 1.0) and 0.95 in {ln.get_xdata()[0] for ln in dsr.lines}
