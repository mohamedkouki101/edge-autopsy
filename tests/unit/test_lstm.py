"""P7 N1-N2: sequence builder and LSTM forecaster (PLAN §7.1, PREREGISTRATION §7)."""

import numpy as np
import pandas as pd
import pytest

from edge_autopsy.models.lstm import lagged_features, sequence_array


def _feats(n_dates=30, n_assets=5, n_feat=3, seed=0, missing=True):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2000-01-07", periods=n_dates, freq="W-FRI")
    idx = pd.MultiIndex.from_product(
        [dates, [f"A{i}" for i in range(n_assets)]], names=["date", "asset"]
    )
    f = pd.DataFrame(
        rng.normal(size=(len(idx), n_feat)), index=idx, columns=[f"f{j}" for j in range(n_feat)]
    )
    if missing:  # an asset that enters late and a hole
        f.loc[(dates[:7], "A3"), :] = np.nan
        f.iloc[40, 1] = np.nan
    return f


# ---------------------------------------------------------------- N1 sequence builder


def test_last_time_step_of_each_sequence_is_the_tabular_feature_row():
    """N1 acceptance: same information, sequence form; step L-1 = the row itself."""
    f = _feats()
    for L in (1, 4, 12):
        X = lagged_features(f, L)
        assert X.index.equals(f.index)
        seq = sequence_array(X, L, fill=None)
        assert seq.shape == (len(f), L, f.shape[1])
        np.testing.assert_array_equal(seq[:, -1, :], f.to_numpy())  # NaN == NaN here


def test_step_k_back_is_the_same_asset_k_rebalance_dates_earlier():
    f = _feats()
    L = 4
    seq = sequence_array(lagged_features(f, L), L, fill=None)
    dates = f.index.get_level_values("date").unique()
    pos = {d: i for i, d in enumerate(dates)}
    for r, (d, a) in enumerate(f.index):
        for k in range(L):
            i = pos[d] - k
            want = f.loc[(dates[i], a)].to_numpy() if i >= 0 else np.full(f.shape[1], np.nan)
            np.testing.assert_array_equal(seq[r, L - 1 - k], want)


def test_sequences_never_use_a_later_rebalance_date():
    """K2 for the sequence form: poisoning every feature after t leaves t's sequence alone."""
    f = _feats()
    t = f.index.get_level_values("date").unique()[15]
    poisoned = f.copy()
    poisoned[poisoned.index.get_level_values("date") > t] = 1e9
    a = lagged_features(f, 12)
    b = lagged_features(poisoned, 12)
    keep = a.index.get_level_values("date") <= t
    pd.testing.assert_frame_equal(a[keep], b[keep])


def test_l1_is_the_tabular_matrix_and_columns_run_oldest_to_newest():
    f = _feats()
    X1 = lagged_features(f, 1)
    np.testing.assert_array_equal(X1.to_numpy(), f.to_numpy())
    X3 = lagged_features(f, 3)
    assert list(X3.columns) == [f"{c}_lag{k}" for k in (2, 1, 0) for c in f.columns]


def test_a_shorter_sequence_is_the_tail_of_a_longer_one():
    """One feature matrix (built at L_max = 12) serves every L in the grid."""
    f = _feats()
    X12 = lagged_features(f, 12)
    np.testing.assert_array_equal(
        sequence_array(X12, 4, fill=None), sequence_array(lagged_features(f, 4), 4, fill=None)
    )
    with pytest.raises(ValueError, match="lag"):
        sequence_array(lagged_features(f, 4), 12)


def test_missing_values_are_filled_with_zero_like_ridge():
    f = _feats()
    seq = sequence_array(lagged_features(f, 4), 4)  # default fill = 0 (median rank / mean z)
    assert seq.dtype == np.float64 and np.isfinite(seq).all()
    raw = sequence_array(lagged_features(f, 4), 4, fill=None)
    np.testing.assert_array_equal(seq, np.nan_to_num(raw, nan=0.0))


# ---------------------------------------------------------------- N2 LSTM forecaster

from edge_autopsy.config import load_config  # noqa: E402
from edge_autopsy.models.lstm import (  # noqa: E402
    L_MAX,
    LSTM_FIXED,
    LSTM_GRID,
    LSTMForecaster,
    MLPForecaster,
    lstm_model,
    nn_refit_params,
)
from edge_autopsy.tuning import grid  # noqa: E402

CFG = load_config("configs/base.yaml")


def _seq_xy(n_dates=40, n_assets=8, n_feat=3, L=4, seed=0, target="oldest", noise=0.0):
    """Lagged table + a target read off one step of the sequence."""
    f = _feats(n_dates, n_assets, n_feat, seed, missing=False)
    X = lagged_features(f, L_MAX)
    k = {"oldest": L - 1, "newest": 0}[target]
    rng = np.random.default_rng(seed + 1)
    y = X[f"f0_lag{k}"].fillna(0.0) * 0.1 + rng.normal(0, noise, len(X))
    return X, y.rename("y")


def test_grid_and_fixed_settings_are_the_preregistered_ones():
    assert grid(LSTM_GRID) == [
        {"L": 4, "hidden": 16}, {"L": 4, "hidden": 32},
        {"L": 12, "hidden": 16}, {"L": 12, "hidden": 32},
    ]  # fmt: skip
    assert L_MAX == 12
    assert LSTM_FIXED["layers"] == 1 and LSTM_FIXED["dropout"] == 0.2
    assert LSTM_FIXED["lr"] == 1e-3 and LSTM_FIXED["patience"] == 10
    spec = lstm_model(CFG)
    assert spec.name == "lstm" and spec.configs == grid(LSTM_GRID)
    m = LSTMForecaster({"L": 4, "hidden": 16}, seed=0)
    net = m._build(3)
    assert net.lstm.num_layers == 1 and net.lstm.batch_first and net.lstm.hidden_size == 16
    assert net.drop.p == 0.2


def test_overfits_a_tiny_synthetic_set():
    """N2 sanity: no noise, a few hundred rows, enough epochs -> training MSE near 0."""
    X, y = _seq_xy(n_dates=16, n_assets=8)
    m = LSTMForecaster({"L": 4, "hidden": 32, "n_epochs": 300}, seed=0, batch_size=32)
    m.fit(X, y, None, None)
    mse = float(((m.predict(X) - y) ** 2).mean())
    assert mse < 0.05 * float(y.var())


@pytest.mark.parametrize("target", ["oldest", "newest"])
def test_the_lstm_reads_the_whole_sequence_and_the_mlp_only_the_last_row(target):
    """Oldest-step target: the L=4 LSTM learns it, the MLP (row t only) can't. Newest-step
    target: both learn it (the LSTM output is read after the last step, not the first)."""
    X, y = _seq_xy(n_dates=40, n_assets=8, target=target)
    lstm = LSTMForecaster({"L": 4, "hidden": 16, "n_epochs": 150}, seed=0, batch_size=64)
    mlp = MLPForecaster({"hidden": 16, "n_epochs": 150}, seed=0, batch_size=64)
    c_lstm = np.corrcoef(lstm.fit(X, y, None, None).predict(X), y)[0, 1]
    c_mlp = np.corrcoef(mlp.fit(X, y, None, None).predict(X), y)[0, 1]
    assert c_lstm > 0.9
    assert abs(c_mlp) < 0.3 if target == "oldest" else c_mlp > 0.9


@pytest.mark.parametrize("cls", [LSTMForecaster, MLPForecaster])
def test_dropout_is_active_in_training_and_off_in_prediction(cls):
    import torch

    X, _ = _seq_xy()
    m = cls({"L": 4, "hidden": 32}, seed=0)
    net, x = m._build(3), m._tensor(X)
    net.train()
    assert not torch.equal(net(x), net(x))
    net.eval()
    assert torch.equal(net(x), net(x))


def test_deterministic_per_seed_within_1e_6():
    X, y = _seq_xy(noise=0.05)
    tr = X.index.get_level_values("date") < X.index.get_level_values("date").unique()[30]
    p = {"L": 4, "hidden": 16}
    runs = [
        LSTMForecaster(p, seed=s).fit(X[tr], y[tr], X[~tr], y[~tr]).predict(X[~tr])
        for s in (3, 3, 4)
    ]
    np.testing.assert_allclose(runs[0], runs[1], rtol=0, atol=1e-6)
    assert np.abs(runs[0].to_numpy() - runs[2].to_numpy()).max() > 1e-4  # seed matters


def test_early_stopping_on_the_validation_fold_keeps_the_best_epoch():
    X, y = _seq_xy(noise=0.3)  # mostly noise: validation loss turns up early
    d = X.index.get_level_values("date").unique()
    tr = X.index.get_level_values("date") < d[25]
    m = LSTMForecaster({"L": 4, "hidden": 32}, seed=0, batch_size=32)
    m.fit(X[tr], y[tr], X[~tr], y[~tr])
    info, curve = m.fit_info_, m.val_curve_
    assert info["epochs_run"] < LSTM_FIXED["max_epochs"]
    assert info["epochs_run"] == info["best_epoch"] + LSTM_FIXED["patience"]
    assert curve[info["best_epoch"] - 1] == min(curve)
    # the restored weights are the best epoch's: validation MSE now = the curve minimum
    mse = float(((m.predict(X[~tr]) - y[~tr]) ** 2).mean())
    assert mse == pytest.approx(min(curve), rel=1e-5)


def test_refit_uses_the_mean_best_epoch_of_the_inner_folds_and_needs_epochs():
    trial = {"params": {"L": 4, "hidden": 16}, "fit_info": [
        {"best_epoch": 3}, {"best_epoch": 6}, {"best_epoch": 10}]}  # fmt: skip
    assert nn_refit_params(trial) == {"L": 4, "hidden": 16, "n_epochs": 6}
    X, y = _seq_xy()
    with pytest.raises(ValueError, match="n_epochs"):
        LSTMForecaster({"L": 4, "hidden": 16}, seed=0).fit(X, y, None, None)


def test_prediction_ignores_lags_beyond_l_and_keeps_the_index():
    X, y = _seq_xy()
    m = LSTMForecaster({"L": 4, "hidden": 16, "n_epochs": 5}, seed=0).fit(X, y, None, None)
    p = m.predict(X)
    assert isinstance(p, pd.Series) and p.index.equals(X.index)
    far = X.copy()
    far[[c for c in X.columns if int(c.rsplit("_lag", 1)[1]) >= 4]] = 123.0
    pd.testing.assert_series_equal(m.predict(far), p)


_ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]
_PANEL = _ROOT / "data" / "processed" / "panel.parquet"


@pytest.mark.data
@pytest.mark.skipif(not _PANEL.exists(), reason="no local panel")
def test_real_dev_sequences_end_in_the_tabular_feature_row():
    """N1 acceptance on the real dev table: the LSTM spec's X, step 12 = the 14 features."""
    from edge_autopsy.data.load import load_universe
    from edge_autopsy.features import FEATURES, universe_features

    sp = CFG.split
    u = load_universe(_PANEL, CFG.universe, end=sp.dev_test_end, holdout_start=sp.holdout_start)
    tab = universe_features(u, CFG)
    X = lstm_model(CFG).features(u)
    assert X.shape == (len(tab), L_MAX * len(FEATURES)) and X.index.equals(tab.index)
    seq = sequence_array(X, L_MAX, fill=None)
    np.testing.assert_array_equal(seq[:, -1, :], tab.to_numpy())
    assert X.index.get_level_values("date").max() <= pd.Timestamp(sp.dev_test_end)


def test_a9_fairness_specs_share_features_labels_and_budget():
    """A9: LSTM L=1 vs an MLP of the same width vs XGBoost on 4 flattened lags."""
    from edge_autopsy.models.lstm import a9_models
    from edge_autopsy.models.xgb import XGB_GRID, XGBForecaster

    specs = {s.name: s for s in a9_models(CFG)}
    assert set(specs) == {"lstm_l1", "mlp", "xgb_lag4"}
    assert specs["lstm_l1"].configs == [{"L": 1, "hidden": 16}, {"L": 1, "hidden": 32}]
    assert specs["mlp"].configs == [{"hidden": 16}, {"hidden": 32}]
    assert specs["xgb_lag4"].configs == grid(XGB_GRID)
    assert isinstance(specs["mlp"].factory({"hidden": 16}), MLPForecaster)
    assert isinstance(specs["xgb_lag4"].factory(grid(XGB_GRID)[0]), XGBForecaster)
    assert specs["xgb_lag4"].params["L"] == 4 and specs["lstm_l1"].params["L_max"] == 1


@pytest.mark.slow
def test_lstm_runs_through_the_walk_forward_runner(tmp_path):
    """Integration: the runner's X (long, lagged), demeaned y, inner folds and refit."""
    import datetime as dt
    import json
    from functools import partial

    from edge_autopsy.runner import run_experiment
    from tests.unit.test_baselines_dev import _synthetic_panel

    panel = tmp_path / "panel.parquet"
    _synthetic_panel(panel)
    cfg = CFG.model_copy(
        update={"split": CFG.split.model_copy(update={"dev_test_start": dt.date(2015, 1, 1)})}
    )
    fast = partial(LSTMForecaster, max_epochs=3, patience=1)
    spec = lstm_model(cfg, {"L": [4], "hidden": [16]}, forecaster=fast)
    r = run_experiment(
        cfg, spec, panel_path=panel, log_path=tmp_path / "e.jsonl",
        results_dir=tmp_path / "results", data_version="test", config_path="x",
    )  # fmt: skip
    assert r["model"] == "lstm" and r["n_inner_trials"] == 1
    trials = json.loads((tmp_path / r["results_path"] / "trials.json").read_text())
    for f in trials:
        assert f["refit_params"]["n_epochs"] >= 1
        assert all(1 <= i["best_epoch"] <= 3 for i in f["trials"][0]["fit_info"])
    assert r["metrics"]["ic_mean"] is not None
