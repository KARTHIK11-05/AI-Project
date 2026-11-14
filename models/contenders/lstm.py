"""The LSTM contender (TRD 9.1, D38): one global sequence model across all tickers.

Each event's input is the last SEQUENCE_DAYS rows of `features.ml_features.sequence_features`
(the SEQUENCE_FEATURES columns) ending on its signal date, from prices read up to that date;
a shorter history is padded with NaN at the start. Inputs are normalised per feature with
the mean and standard deviation of the training events' windows (all their days), missing
values set to 0 and the result clipped to [-LSTM_CLIP, LSTM_CLIP].

The network is an LSTM (`layers`, `hidden`, `dropout`) whose last hidden state goes through
dropout and a linear layer to a logit, trained with binary cross-entropy and Adam
(`learning_rate`) for LSTM_EPOCHS epochs of LSTM_BATCH_SIZE. LSTM_SEEDS networks are trained
with seeds SEED, SEED + 1, ... and their probabilities averaged. Everything runs on the CPU
with fixed seeds, so two fits on the same events give the same probabilities.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import config
from data.db import QuarantinedTickerError, UnknownTickerError, get_ohlcv
from features.ml_features import sequence_features
from models.base import suggest


class _Net(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


class LstmContender:
    name = "lstm"

    @staticmethod
    def search_space(trial) -> dict:
        return suggest(trial, config.LSTM_SEARCH)

    def __init__(self, reader=None, **params):
        unknown = set(params) - {n for n, _ in config.LSTM_DEFAULTS}
        if unknown:
            raise TypeError(f"lstm: unknown parameter(s) {sorted(unknown)}")
        self.reader = reader
        self.params = {**dict(config.LSTM_DEFAULTS), **params}
        self.seeds = [config.SEED + k for k in range(config.LSTM_SEEDS)]
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.nets: list[_Net] = []

    # --- inputs -----------------------------------------------------------------------

    def sequences(self, events: pd.DataFrame) -> np.ndarray:
        """Raw windows, shape (events, SEQUENCE_DAYS, features), NaN where unknown. Each
        ticker is read once, up to its latest signal date in `events`."""
        days, width = config.SEQUENCE_DAYS, len(config.SEQUENCE_FEATURES)
        out = np.full((len(events), days, width), np.nan)
        read = self.reader or get_ohlcv
        positions = pd.RangeIndex(len(events))
        for ticker, rows in pd.DataFrame({"ticker": events["ticker"].to_numpy(),
                                          "day": pd.to_datetime(events["signal_date"]).to_numpy()},
                                         index=positions).groupby("ticker", sort=True):
            last = rows["day"].max()
            try:
                ohlcv = read(ticker, None, last.date(), last.date())
            except (QuarantinedTickerError, UnknownTickerError):
                continue
            feats = sequence_features(ohlcv).to_numpy(dtype="float64")
            for pos, day in rows["day"].items():
                if day not in ohlcv.index:
                    continue
                i = ohlcv.index.get_loc(day)
                window = feats[max(0, i - days + 1): i + 1]
                out[pos, days - len(window):] = window
        return out

    def normalise(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.std
        return np.clip(np.nan_to_num(Z, nan=0.0), -config.LSTM_CLIP, config.LSTM_CLIP)

    # --- the SetupModel interface ----------------------------------------------------

    def fit(self, events: pd.DataFrame, asof: pd.Timestamp) -> None:
        if events.empty:
            raise ValueError("lstm: no events to fit on")
        X = self.sequences(events)
        flat = X.reshape(-1, X.shape[-1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN feature columns
            mean, std = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
        self.mean = np.where(np.isfinite(mean), mean, 0.0)
        self.std = np.where(np.isfinite(std) & (std > 0), std, 1.0)
        x = torch.tensor(self.normalise(X), dtype=torch.float32)
        y = torch.tensor(events["label"].to_numpy(dtype="float32"))
        self.nets = [self._train(x, y, seed) for seed in self.seeds]

    def _new_net(self) -> _Net:
        return _Net(len(config.SEQUENCE_FEATURES), int(self.params["hidden"]),
                    int(self.params["layers"]), float(self.params["dropout"]))

    def _train(self, x: torch.Tensor, y: torch.Tensor, seed: int) -> _Net:
        torch.manual_seed(seed)
        net = self._new_net()
        optimiser = torch.optim.Adam(net.parameters(), lr=float(self.params["learning_rate"]))
        loss_fn = nn.BCEWithLogitsLoss()
        order = torch.Generator().manual_seed(seed)
        net.train()
        for _ in range(config.LSTM_EPOCHS):
            perm = torch.randperm(len(x), generator=order)
            for start in range(0, len(x), config.LSTM_BATCH_SIZE):
                idx = perm[start: start + config.LSTM_BATCH_SIZE]
                optimiser.zero_grad()
                loss_fn(net(x[idx]), y[idx]).backward()
                optimiser.step()
        net.eval()
        return net

    def member_proba(self, events: pd.DataFrame) -> np.ndarray:
        """Each network's probabilities, shape (events, LSTM_SEEDS)."""
        if not self.nets:
            raise RuntimeError("lstm: call fit before predict_proba")
        x = torch.tensor(self.normalise(self.sequences(events)), dtype=torch.float32)
        with torch.no_grad():
            return np.column_stack([torch.sigmoid(net(x)).double().numpy() for net in self.nets])

    def predict_proba(self, events: pd.DataFrame) -> pd.Series:
        return pd.Series(self.member_proba(events).mean(axis=1), index=events.index,
                         dtype="float64", name="proba")

    def save(self, path: Path) -> None:
        if not self.nets:
            raise RuntimeError("lstm: nothing to save before fit")
        torch.save({"name": self.name, "params": self.params, "seeds": self.seeds,
                    "mean": torch.tensor(self.mean), "std": torch.tensor(self.std),
                    "states": [net.state_dict() for net in self.nets]}, Path(path))

    @classmethod
    def load(cls, path: Path) -> "LstmContender":
        data = torch.load(Path(path), weights_only=True)
        model = cls(**data["params"])
        model.seeds = list(data["seeds"])
        model.mean, model.std = data["mean"].numpy(), data["std"].numpy()
        for state in data["states"]:
            net = model._new_net()
            net.load_state_dict(state)
            net.eval()
            model.nets.append(net)
        return model
