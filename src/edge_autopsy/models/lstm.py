"""LSTM forecaster and its sequence builder (P7 N1-N2; PLAN §7.1, PREREGISTRATION §7).

N1, same information in sequence form: the input at (t, asset) is the 14-feature row of that
asset at each of the last L rebalance dates, oldest first, so the last step *is* the tabular
row. No new inputs. `lagged_features` widens the long feature table into columns
`<feature>_lag<k>` (k rebalance dates back, oldest block first); a column only ever reads a
row at the same or an earlier rebalance date. One table built at L_max serves every L in the
grid (a shorter sequence is the tail of a longer one), and the same table flattened is the
XGBoost input of the fairness ablation A9.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def lagged_features(feats: pd.DataFrame, L: int) -> pd.DataFrame:
    """Long (date, asset) feature frame -> columns `<f>_lag<k>` for k = L-1 .. 0.

    Lags count rebalance dates (the dates in `feats`), per asset. Before an asset's first
    row, or before the first date, a lag is NaN.
    """
    if L < 1:
        raise ValueError(f"L must be >= 1, got {L}")
    dates = feats.index.get_level_values("date").unique().sort_values()
    wide = feats.unstack("asset").reindex(dates)  # columns (feature, asset)
    blocks = []
    for k in range(L - 1, -1, -1):
        st = wide.shift(k).stack("asset", future_stack=True)
        st = st.reindex(feats.index)[list(feats.columns)]
        st.columns = [f"{c}_lag{k}" for c in feats.columns]
        blocks.append(st)
    return pd.concat(blocks, axis=1)


def _base_features(X: pd.DataFrame) -> list[str]:
    return [c.rsplit("_lag", 1)[0] for c in X.columns if c.rsplit("_lag", 1)[1] == "0"]


def sequence_array(X: pd.DataFrame, L: int, fill: float | None = 0.0) -> np.ndarray:
    """(n, L, n_features) float64 array, step L-1 = lag 0 (the row itself).

    `fill` replaces missing values (0 = the median rank / long-run mean z, as for ridge);
    None keeps NaN (tests).
    """
    base = _base_features(X)
    cols = [f"{f}_lag{k}" for k in range(L - 1, -1, -1) for f in base]
    missing = [c for c in cols if c not in X.columns]
    if missing:
        raise ValueError(f"X has no lag columns for L={L} (e.g. {missing[0]})")
    a = X[cols].to_numpy(dtype=np.float64).reshape(len(X), L, len(base))
    return a if fill is None else np.nan_to_num(a, nan=fill)


# ---------------------------------------------------------------- N2 forecaster

# PREREGISTRATION §7: L {4, 12} x hidden {16, 32}; 1 layer, dropout 0.2, Adam lr 1e-3, MSE on
# the demeaned target, early stopping on the inner fold (patience 10), batch_first.
# Not pre-registered, fixed before any LSTM fit and never tuned (P7 rulings): dropout sits on
# the last hidden state before the linear head (torch's LSTM dropout acts only between
# layers, a no-op with 1 layer); batch 512; at most 200 epochs; 1 CPU thread (determinism).
LSTM_GRID = {"L": [4, 12], "hidden": [16, 32]}
L_MAX = max(LSTM_GRID["L"])
LSTM_FIXED = {
    "layers": 1,
    "dropout": 0.2,
    "lr": 1e-3,
    "loss": "mse",
    "patience": 10,
    "max_epochs": 200,
    "batch_size": 512,
    "threads": 1,
    "missing": "fill 0",
    "head": "dropout -> linear on the last hidden state",
}


def _nets():
    import torch
    from torch import nn

    class LSTMNet(nn.Module):
        def __init__(self, n_in: int, hidden: int, dropout: float):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, num_layers=1, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(self.drop(out[:, -1, :])).squeeze(-1)

    class MLPNet(nn.Module):
        """A9: one hidden layer of the same width on the last step (row t) only."""

        def __init__(self, n_in: int, hidden: int, dropout: float):
            super().__init__()
            self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            return self.head(self.body(x[:, -1, :])).squeeze(-1)

    return torch, LSTMNet, MLPNet


class LSTMForecaster:
    """fit(X, y, X_val, y_val) / predict(X) on a `lagged_features` table (tuning protocol).

    With a validation fold: train up to max_epochs, stop after `patience` epochs without a
    lower validation MSE, restore the best epoch. Without one (final refit): exactly
    params["n_epochs"] epochs (`nn_refit_params`). Each fit reseeds torch from `seed`, so a
    fit does not depend on what ran before it.
    """

    kind = "lstm"

    def __init__(self, params: dict, seed: int, **fixed):
        self.params, self.seed = dict(params), int(seed)
        self.fixed = {**LSTM_FIXED, **fixed}

    @property
    def L(self) -> int:
        return int(self.params.get("L", 1))

    def _build(self, n_in: int):
        _, LSTMNet, MLPNet = _nets()
        net = LSTMNet if self.kind == "lstm" else MLPNet
        return net(n_in, int(self.params["hidden"]), float(self.fixed["dropout"]))

    def _tensor(self, X: pd.DataFrame):
        import torch

        return torch.from_numpy(sequence_array(X, self.L).astype(np.float32))

    def fit(self, X: pd.DataFrame, y: pd.Series, X_val=None, y_val=None):
        torch, _, _ = _nets()
        fx = self.fixed
        if X_val is None and "n_epochs" not in self.params:
            raise ValueError("a fit without a validation fold needs an explicit n_epochs")
        torch.set_num_threads(int(fx["threads"]))
        torch.manual_seed(self.seed)
        xt = self._tensor(X)
        yt = torch.from_numpy(y.to_numpy(dtype=np.float32))
        self.net_ = net = self._build(xt.shape[2])
        opt = torch.optim.Adam(net.parameters(), lr=float(fx["lr"]))
        gen = torch.Generator().manual_seed(self.seed)
        bs, n = int(fx["batch_size"]), len(yt)
        if X_val is not None:
            xv = self._tensor(X_val)
            yv = torch.from_numpy(y_val.to_numpy(dtype=np.float32))
        epochs = int(self.params["n_epochs"]) if X_val is None else int(fx["max_epochs"])
        best, best_epoch, best_state, curve = np.inf, 0, None, []
        for epoch in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(n, generator=gen)
            for i in range(0, n, bs):
                b = perm[i : i + bs]
                opt.zero_grad()
                loss = torch.mean((net(xt[b]) - yt[b]) ** 2)
                loss.backward()
                opt.step()
            if X_val is None:
                continue
            net.eval()
            with torch.no_grad():
                v = float(torch.mean((net(xv) - yv) ** 2))
            curve.append(v)
            if v < best:
                best, best_epoch = v, epoch
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            elif epoch - best_epoch >= int(fx["patience"]):
                break
        if X_val is None:
            self.fit_info_ = {"n_epochs": epochs}
        else:
            net.load_state_dict(best_state)
            self.fit_info_ = {"best_epoch": best_epoch, "epochs_run": len(curve),
                              "best_val_mse": best}  # fmt: skip
        self.val_curve_ = curve
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        torch, _, _ = _nets()
        self.net_.eval()
        with torch.no_grad():
            p = self.net_(self._tensor(X)).numpy().astype(np.float64)
        return pd.Series(p, index=X.index, name="pred")


class MLPForecaster(LSTMForecaster):
    """A9 fairness ablation: same trainer, same hidden width, input = row t only (L = 1)."""

    kind = "mlp"


def nn_refit_params(trial: dict) -> dict:
    """Selected config + the mean early-stopping epoch over its inner folds."""
    epochs = [i["best_epoch"] for i in trial["fit_info"]]
    return {**trial["params"], "n_epochs": max(1, int(round(float(np.mean(epochs)))))}


def lstm_model(cfg, grid_spec: dict | None = None, name: str = "lstm", forecaster=None):
    """LearnedModel for the runner: 14 features at the last L_max rebalance dates."""
    from functools import partial

    from edge_autopsy.features import universe_features
    from edge_autopsy.runner import LearnedModel
    from edge_autopsy.tuning import grid

    spec = LSTM_GRID if grid_spec is None else grid_spec
    l_max = max(spec.get("L", [1]))
    return LearnedModel(
        name,
        partial(forecaster or LSTMForecaster, seed=cfg.seed),
        grid(spec),
        lambda u: lagged_features(universe_features(u, cfg), l_max),
        params={**LSTM_FIXED, "L_max": l_max, "refit_epochs": "mean inner best_epoch"},
        refit_params=nn_refit_params,
    )


def a9_models(cfg) -> list:
    """Fairness ablation A9 (PREREG §7, §9): separates "sequence architecture" from "more
    history". LSTM with L = 1 (no sequence) and an MLP of the same widths on row t; XGBoost
    (its pre-registered grid) on the 14 features at the last 4 rebalance dates, flattened."""
    import dataclasses

    from edge_autopsy.features import universe_features
    from edge_autopsy.models.xgb import xgb_model

    hidden = LSTM_GRID["hidden"]
    xgb = xgb_model(cfg)
    return [
        lstm_model(cfg, {"L": [1], "hidden": hidden}, name="lstm_l1"),
        lstm_model(cfg, {"hidden": hidden}, name="mlp", forecaster=MLPForecaster),
        dataclasses.replace(
            xgb,
            name="xgb_lag4",
            features=lambda u: lagged_features(universe_features(u, cfg), 4),
            params={**xgb.params, "L": 4, "input": "14 features at the last 4 rebalance dates"},
        ),  # fmt: skip
    ]
