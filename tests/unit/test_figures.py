"""F5: leak-lab bar chart (PLAN §8.2 output). Two panels (net Sharpe, IC), one bar per row,
honest in neutral gray, leaks in the accent; written as a PNG."""

import matplotlib
import pandas as pd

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
