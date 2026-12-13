"""Modül 1 modelleri.

1. Random Forest: el yapımı öznitelikler (FFT bant gücü, dalgacık, morfoloji, RR).
   Sınıf dengesizliği `class_weight="balanced_subsample"` ile ele alınır.
   Hiperparametreler DS1 içinde kayıt (hasta) gruplu çapraz doğrulamayla seçilir.
2. 1D-CNN: ham (filtrelenmiş) atım penceresini doğrudan öğrenir; RR öznitelikleri
   evrişim çıktısıyla birleştirilir (ritim bilgisi tek atımın biçiminde yoktur).
   Ağırlıklı çapraz entropi; erken durdurma DS1 içinden ayrılmış hastalarla.
"""
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, ParameterSampler
from torch import nn

from src.common.config import SEED

N_CLASSES = 4

RF_SPACE = {
    "max_depth": [8, 12, 16, 24, None],
    "min_samples_leaf": [1, 5, 20, 50],
    "max_features": ["sqrt", 0.3],
}


def make_rf(**params) -> RandomForestClassifier:
    """Dengesiz sınıflar için `balanced_subsample` ağırlıklı, sabit tohumlu Random Forest."""
    return RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=SEED, **params)


def tune_rf(X, y, groups, n_iter: int = 10, n_splits: int = 4):
    """Kayıt-gruplu K-katlı CV (aynı hasta hem eğitim hem doğrulamada olmaz), makro F1."""
    cv = GroupKFold(n_splits=n_splits)
    results = []
    for params in ParameterSampler(RF_SPACE, n_iter=n_iter, random_state=SEED):
        scores = []
        for tr, va in cv.split(X, y, groups):
            model = make_rf(**params).fit(X[tr], y[tr])
            scores.append(f1_score(y[va], model.predict(X[va]), average="macro",
                                   labels=range(N_CLASSES), zero_division=0))
        results.append({**params, "CV makro F1": np.mean(scores), "CV std": np.std(scores)})
        print(f"    RF {params} → {np.mean(scores):.4f}", flush=True)
    best = max(results, key=lambda r: r["CV makro F1"])
    best_params = {k: best[k] for k in RF_SPACE}
    return best_params, results


# --------------------------------------------------------------------------- #
# 1D-CNN
# --------------------------------------------------------------------------- #
class BeatCNN(nn.Module):
    """Atım dalga biçimi (4 Conv1d bloğu) ile RR özniteliklerini birleştiren 1D-CNN."""
    def __init__(self, n_rr: int = 7):
        super().__init__()

        def block(c_in, c_out, k):
            """Conv1d → BatchNorm → ReLU → MaxPool(2) bloğu."""
            return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2),
                                 nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2))

        self.features = nn.Sequential(block(1, 16, 7), block(16, 32, 5), block(32, 64, 5),
                                      block(64, 64, 3), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(64 + n_rr, 64), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(64, N_CLASSES))

    def forward(self, beat, rr):
        """Konvolüsyon özniteliklerini RR vektörüyle birleştirip sınıf logit'lerini döndürür."""
        return self.head(torch.cat([self.features(beat.unsqueeze(1)), rr], dim=1))


class CNNClassifier:
    """sklearn benzeri sarmalayıcı: fit(beats, rr, y, val=...) / predict_proba / predict."""

    def __init__(self, lr=1e-3, batch_size=256, max_epochs=40, patience=6):
        self.lr, self.batch_size = lr, batch_size
        self.max_epochs, self.patience = max_epochs, patience

    # Ölçekleme parametreleri yalnızca eğitim atımlarından öğrenilir.
    def _scale(self, beats, rr):
        b = torch.from_numpy(((beats - self.b_mean_) / self.b_std_).astype(np.float32))
        r = torch.from_numpy(((np.log(rr) - self.r_mean_) / self.r_std_).astype(np.float32))
        return b, r

    def fit(self, beats, rr, y, val):
        """Ölçekleme istatistiklerini yalnızca eğitim atımlarından öğrenir ve ağı eğitir.

        Ağırlıklı çapraz entropi kullanılır; doğrulama hastalarındaki makro F1'e
        göre erken durdurulur ve en iyi epok ağırlıkları geri yüklenir.
        """
        torch.manual_seed(SEED)
        self.b_mean_, self.b_std_ = float(beats.mean()), float(beats.std())
        self.r_mean_, self.r_std_ = np.log(rr).mean(0), np.log(rr).std(0)
        b, r = self._scale(beats, rr)
        t = torch.from_numpy(y).long()
        vb, vr = self._scale(val[0], val[1])

        counts = np.bincount(y, minlength=N_CLASSES)
        weights = torch.tensor(len(y) / (N_CLASSES * counts), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        self.net = BeatCNN(rr.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        gen = torch.Generator().manual_seed(SEED)
        best, best_state, wait, self.history_ = -1, None, 0, []
        for epoch in range(self.max_epochs):
            self.net.train()
            order = torch.randperm(len(t), generator=gen)
            total = 0.0
            for i in range(0, len(t), self.batch_size):
                idx = order[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.net(b[idx], r[idx]), t[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            val_f1 = f1_score(val[2], self._predict_scaled(vb, vr).argmax(1), average="macro",
                              labels=range(N_CLASSES), zero_division=0)
            self.history_.append({"epoch": epoch + 1, "train_loss": total / len(t),
                                  "val_macro_f1": val_f1})
            if val_f1 > best:
                best, wait = val_f1, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.best_epoch_ = int(np.argmax([h["val_macro_f1"] for h in self.history_])) + 1
        return self

    def _predict_scaled(self, b, r):
        self.net.eval()
        with torch.no_grad():
            out = [torch.softmax(self.net(b[i:i + 4096], r[i:i + 4096]), 1)
                   for i in range(0, len(b), 4096)]
        return torch.cat(out).numpy()

    def predict_proba(self, beats, rr):
        """Eğitimde öğrenilen ölçekle sınıf olasılıklarını döndürür."""
        return self._predict_scaled(*self._scale(beats, rr))

    def predict(self, beats, rr):
        """En olası sınıfın indeksini döndürür."""
        return self.predict_proba(beats, rr).argmax(1)


def patient_validation_split(records, y, frac=0.2, seed=SEED):
    """DS1 kayıtlarının ~%20'sini erken durdurma için ayırır; her sınıfın
    doğrulama tarafında da bulunmasını şart koşar (gerekirse tohum ilerletilir)."""
    unique = np.unique(records)
    for s in range(seed, seed + 1000):
        rng = np.random.default_rng(s)
        val_recs = rng.choice(unique, size=max(1, int(round(frac * len(unique)))), replace=False)
        mask = np.isin(records, val_recs)
        if all((y[mask] == c).sum() >= 20 for c in range(N_CLASSES)):
            return ~mask, mask, sorted(val_recs)
    raise RuntimeError("uygun doğrulama bölmesi bulunamadı")
