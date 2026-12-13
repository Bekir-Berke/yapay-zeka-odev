"""Modül 5 modelleri. Ortak arayüz:

    model.fit(train_df)                  → yalnızca eğitim dönemiyle öğrenir
    model.predict(history_df, targets)   → her hedef gün t için 1 adım ileri tahmin;
                                           yük için yalnızca t−1'e kadarki gerçekleşmiş
                                           değerler, t'nin bilinen öznitelikleri (takvim,
                                           sıcaklık tahmini) kullanılır.

- Mevsimsel naif: ŷₜ = yₜ₋₇ (MASE'in ölçeği ve taban çizgisi).
- SARIMAX(p,0,q)(P,1,Q)₇ + dışsal değişkenler (derece-gün, tatil, yıllık Fourier).
- Prophet: toplamsal trend + mevsimsellik + regresörler. Gecikmeli yük kullanmaz;
  bu yüzden tüm test yılını eğitim sonundan tahmin eder (yapısal dezavantaj).
- LSTM / GRU: 28 günlük kayan pencere + hedef günün bilinen öznitelikleri.
"""
import logging
import warnings

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from src.common.config import SEED
from src.m5_timeseries.preprocess import (EXOG, NEXT_FEATURES, SEASON,
                                          SEQ_FEATURES, Scaler, make_windows)

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)


class SeasonalNaive:
    """Taban çizgisi: bir hafta önceki aynı günün yükünü tahmin eder."""
    name = "Mevsimsel naif (t−7)"

    def fit(self, train):
        """Öğrenilecek parametre yok."""
        return self

    def predict(self, history, targets):
        """Hedef günler için t−7 değerlerini döndürür (yalnızca geçmiş kullanılır)."""
        return history["load"].shift(SEASON).loc[targets].to_numpy()


# --------------------------------------------------------------------------- #
# SARIMAX
# --------------------------------------------------------------------------- #
def _fit_sarimax(y, X, order, seasonal_order):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, exog=X, order=order, seasonal_order=seasonal_order).fit(
            disp=False, maxiter=300)


def select_sarima_order(train: pd.DataFrame) -> pd.DataFrame:
    """Durağanlık testlerine göre d = 0, D = 1 sabit; (p, q, P, Q) AIC ile seçilir."""
    grid = [((p, 0, q), (P, 1, Q, SEASON))
            for p in range(3) for q in range(3) for P in range(2) for Q in range(2)]

    def score(order, seasonal):
        """Bir (p, d, q)(P, D, Q, s) kombinasyonunun AIC/BIC değerini döndürür; yakınsamazsa ∞."""
        try:
            res = _fit_sarimax(train["load"], train[EXOG], order, seasonal)
            return {"order": order, "seasonal_order": seasonal, "AIC": res.aic, "BIC": res.bic}
        except Exception:  # yakınsamayan kombinasyonlar
            return {"order": order, "seasonal_order": seasonal, "AIC": np.inf, "BIC": np.inf}

    rows = Parallel(n_jobs=-1)(delayed(score)(o, s) for o, s in grid)
    return pd.DataFrame(rows).sort_values("AIC").reset_index(drop=True)


class SarimaxModel:
    """Dışsal değişkenli SARIMAX; parametreler bir kez eğitimde tahmin edilir."""
    name = "SARIMAX"

    def __init__(self, order, seasonal_order):
        self.order, self.seasonal_order = order, seasonal_order

    def fit(self, train):
        """SARIMAX parametrelerini eğitim dönemi üzerinde tahmin eder."""
        self.res = _fit_sarimax(train["load"], train[EXOG], self.order, self.seasonal_order)
        return self

    def predict(self, history, targets):
        """Sabit parametrelerle Kalman filtresi üzerinden bir adım ileri tahmin üretir."""
        hist = history.loc[:targets[-1]]
        # Parametreler sabit; Kalman filtresi yeni gözlemleri işler (yeniden fit yok).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = self.res.apply(hist["load"], exog=hist[EXOG], refit=False)
            pred = res.get_prediction(start=targets[0], end=targets[-1], dynamic=False)
        return pred.predicted_mean.loc[targets].to_numpy()


# --------------------------------------------------------------------------- #
# Prophet
# --------------------------------------------------------------------------- #
PROPHET_REGRESSORS = ["hdd", "cdd", "holiday", "xmas"]


class ProphetModel:
    """Yıllık/haftalık mevsimsellik ve dışsal regresörlü Prophet modeli."""
    name = "Prophet"

    def fit(self, train):
        """Prophet'i eğitim dönemi ve regresörlerle uydurur."""
        from prophet import Prophet

        self.model = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                             daily_seasonality=False, uncertainty_samples=0)
        for r in PROPHET_REGRESSORS:
            self.model.add_regressor(r)
        frame = train[PROPHET_REGRESSORS].assign(ds=train.index, y=train["load"].to_numpy())
        self.model.fit(frame.reset_index(drop=True))
        return self

    def predict(self, history, targets):
        """Hedef günlerin regresörleriyle tahmin üretir."""
        future = history.loc[targets, PROPHET_REGRESSORS].assign(ds=targets)
        return self.model.predict(future.reset_index(drop=True))["yhat"].to_numpy()


# --------------------------------------------------------------------------- #
# LSTM / GRU
# --------------------------------------------------------------------------- #
class RNNNet(nn.Module):
    """Pencere → RNN → son gizli durum ⊕ hedef günün öznitelikleri → MLP → ŷ."""

    def __init__(self, cell: str, hidden: int = 64):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(len(SEQ_FEATURES), hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + len(NEXT_FEATURES), 32), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x_seq, x_next):
        """Dizinin son gizli durumunu hedef günün dışsal öznitelikleriyle birleştirir."""
        out, _ = self.rnn(x_seq)
        return self.head(torch.cat([out[:, -1], x_next], dim=1))


class RNNForecaster:
    """Kayan pencereli LSTM/GRU tahmincisi; ölçek yalnızca eğitim verisinden öğrenilir."""
    def __init__(self, cell="lstm", window=28, hidden=64, lr=1e-3, batch_size=32,
                 max_epochs=300, patience=25, val_frac=0.15):
        self.cell, self.window, self.hidden = cell, window, hidden
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience, self.val_frac = max_epochs, patience, val_frac
        self.name = cell.upper()

    def fit(self, train):
        """Ölçekleyiciyi eğitimde uydurur, pencereleri üretir ve ağı eğitir.

        Erken durdurma için doğrulama kümesi eğitim döneminin son %15'idir
        (kronolojik); karıştırılmış bir ayrım kullanılmaz.
        """
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        self.scaler = Scaler().fit(train)
        scaled = self.scaler.transform(train)
        X_seq, X_next, y = make_windows(scaled, train.index[self.window:], self.window)
        # Erken durdurma için kronolojik doğrulama: eğitim penceresinin son %15'i.
        cut = int(len(y) * (1 - self.val_frac))
        tensors = [torch.from_numpy(a) for a in (X_seq, X_next, y)]
        tr = [t[:cut] for t in tensors]
        va = [t[cut:] for t in tensors]

        self.net = RNNNet(self.cell, self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()
        gen = torch.Generator().manual_seed(SEED)
        best, best_state, wait, self.history_ = np.inf, None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            order = torch.randperm(cut, generator=gen)
            for i in range(0, cut, self.batch_size):
                idx = order[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(tr[0][idx], tr[1][idx]).squeeze(-1), tr[2][idx])
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                val = loss_fn(self.net(va[0], va[1]).squeeze(-1), va[2]).item()
            self.history_.append(val)
            if val < best - 1e-5:
                best, wait = val, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmin(self.history_)) + 1
        return self

    def inputs(self, history, targets):
        """Hedef günler için ölçeklenmiş pencere ve dışsal öznitelik tensörlerini üretir."""
        scaled = self.scaler.transform(history)
        X_seq, X_next, _ = make_windows(scaled, targets, self.window)
        return torch.from_numpy(X_seq), torch.from_numpy(X_next)

    def predict(self, history, targets):
        """Bir adım ileri tahmin üretip GW ölçeğine geri çevirir."""
        self.net.eval()
        with torch.no_grad():
            out = self.net(*self.inputs(history, targets)).squeeze(-1).numpy()
        return self.scaler.inverse_load(out)
