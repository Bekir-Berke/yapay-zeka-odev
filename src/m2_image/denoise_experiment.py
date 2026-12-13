"""Modül 2 – gürültü azaltma deneyi.

    python -m src.m2_image.denoise_experiment

Ana hat (run.py) görüntülere gürültü azaltma uygulamaz. Bu betik, bunun bilinçli
bir tercih olup olmadığını sınar:

1. Gürültü düzeyi: görüntülerdeki gürültünün std'si dalgacık tabanlı tahminciyle
   (Donoho–Johnstone MAD; skimage.restoration.estimate_sigma) ölçülür.
2. İki filtre ön işleme adımı olarak denenir: 3×3 medyan (kenar koruyan) ve
   Gauss (σ = 0,8, 5×5). Filtre her görüntüye ayrı uygulanır ve veriden
   parametre öğrenmez; bu yüzden eğitim/doğrulama/test görüntülerine aynen
   uygulanması sızıntı yaratmaz. Kanal ortalaması/std'si filtrelenmiş EĞİTİM
   görüntülerinden yeniden hesaplanır.
3. Her filtre için Özel CNN, ana hatla aynı ayarlarla (30 epok, aynı tohum)
   yeniden eğitilir; filtresiz model olarak ana hattın kaydedilmiş modeli
   kullanılır. Test metrikleri ve filtresiz modele karşı McNemar testi raporlanır.
4. Dayanıklılık: test görüntülerine artan düzeyde Gauss gürültüsü eklenir;
   filtreli modellerde filtre gürültülü görüntüye uygulanır (ön işlemenin parçası).
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from skimage.restoration import estimate_sigma
from torch.nn import functional as F
from torchvision.transforms.v2 import functional as TF

from src.common.config import OUTPUTS, SEED, set_seed
from src.common.plotting import NEUTRAL, SERIES, savefig
from src.m2_image.models import DEVICE, CustomCNN, predict_proba, train_model
from src.m2_image.preprocess import channel_stats, load_splits, make_loaders
from src.m2_image.run import MODULE, OUT, metrics, save_table, to_img

MODELS_DIR = OUTPUTS / "models" / MODULE
NOISE_LEVELS = (0.0, 0.03, 0.06, 0.10)       # eklenen Gauss gürültüsünün std'si ([0, 1] ölçeği)


# --------------------------------------------------------------------------- #
# Filtreler ([0, 1] float, (N, 3, H, W))
# --------------------------------------------------------------------------- #
def median3(x: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
    """Kanal başına 3×3 medyan filtresi; kenarlarda yansıtmalı dolgu."""
    out = []
    for i in range(0, len(x), chunk):
        b = x[i:i + chunk]
        n, c, h, w = b.shape
        p = F.pad(b.reshape(n * c, 1, h, w), (1, 1, 1, 1), mode="reflect")
        med = F.unfold(p, kernel_size=3).median(dim=1).values      # (n·c, h·w)
        out.append(med.view(n, c, h, w))
    return torch.cat(out)


def gauss(x: torch.Tensor, sigma: float = 0.8) -> torch.Tensor:
    """5×5 çekirdekli Gauss bulanıklaştırma (doğrusal alçak geçiren filtre)."""
    return TF.gaussian_blur(x, kernel_size=[5, 5], sigma=[sigma, sigma])


FILTERS = {"Filtresiz": None, "Medyan 3×3": median3, "Gauss σ = 0,8": gauss}


def apply_uint8(x_uint8: torch.Tensor, fn) -> torch.Tensor:
    """uint8 görüntülere filtreyi uygular ve yeniden uint8'e yuvarlar."""
    if fn is None:
        return x_uint8
    y = fn(x_uint8.float() / 255)
    return (y * 255).round().clamp(0, 255).to(torch.uint8)


def noise_sigma(x_uint8: torch.Tensor, n: int = 1000) -> np.ndarray:
    """Dalgacık tabanlı gürültü std tahmini ([0, 1] ölçeğinde), görüntü başına."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(x_uint8), min(n, len(x_uint8)), replace=False)
    imgs = x_uint8[idx].permute(0, 2, 3, 1).numpy() / 255
    return np.array([estimate_sigma(im, channel_axis=-1, average_sigmas=True) for im in imgs])


# --------------------------------------------------------------------------- #
# Deney
# --------------------------------------------------------------------------- #
def mcnemar_vs_base(y, p_base, p_new) -> tuple[int, int, float]:
    """Filtresiz modele karşı kesin McNemar testi: (yalnız filtresiz doğru, yalnız filtreli doğru, p)."""
    a, b = p_base.argmax(1) == y, p_new.argmax(1) == y
    b01, b10 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b01, b10, p


@torch.no_grad()
def noisy_accuracy(model, x_test_uint8, y, fn, sigma: float) -> float:
    """Test görüntülerine Gauss gürültüsü ekler, (varsa) filtreyi uygular ve doğruluğu ölçer.

    Gürültülü görüntü, gerçek bir kayıttaki gibi 8 bite yuvarlanır; filtre de eğitim
    hattındaki gibi uint8 üzerinde uygulanır. Böylece σ = 0 sonucu ana test
    doğruluğuyla birebir aynıdır."""
    gen = torch.Generator().manual_seed(SEED)
    x = x_test_uint8.float() / 255
    if sigma > 0:
        x = (x + sigma * torch.randn(x.shape, generator=gen)).clamp(0, 1)
    x = apply_uint8((x * 255).round().to(torch.uint8), fn).float() / 255
    model.eval()
    pred = torch.cat([model(x[i:i + 256].to(DEVICE)).argmax(1).cpu()
                      for i in range(0, len(x), 256)]).numpy()
    return float((pred == y).mean())


def plot_examples(x_uint8: torch.Tensor) -> None:
    """Temiz ve gürültülü (σ = 0,06) iki örnek görüntüde filtrelerin etkisi."""
    gen = torch.Generator().manual_seed(SEED)
    imgs = x_uint8[[0, 7]].float() / 255
    noisy = (imgs + 0.06 * torch.randn(imgs.shape, generator=gen)).clamp(0, 1)
    rows = [("temiz", imgs), ("gürültülü (σ = 0,06)", noisy)]
    fig, axes = plt.subplots(4, 3, figsize=(6.4, 8.6))
    fig.subplots_adjust(top=0.93, hspace=0.08, wspace=0.05)
    for r, (label, batch) in enumerate([(f"{lab}", b[i:i + 1]) for i in range(2)
                                        for lab, b in rows]):
        for k, (name, fn) in enumerate(FILTERS.items()):
            img = batch if fn is None else fn(batch)
            axes[r, k].imshow(to_img(img[0].clamp(0, 1)))
            axes[r, k].set_xticks([])
            axes[r, k].set_yticks([])
            axes[r, k].grid(False)
            if r == 0:
                axes[r, k].set_title(name, fontsize=10)
        axes[r, 0].set_ylabel(label, fontsize=9)
    fig.suptitle("Gürültü azaltma filtrelerinin etkisi", y=0.985)
    savefig(fig, MODULE, "denoise_examples")


def plot_robustness(table: pd.DataFrame) -> None:
    """Eklenen gürültü düzeyine göre test doğruluğu, filtre başına bir çizgi."""
    fig, ax = plt.subplots(figsize=(6.6, 4))
    for (name, row), color in zip(table.iterrows(), [NEUTRAL] + list(SERIES[:2])):
        ax.plot([float(c) for c in table.columns], row.values, "o-", color=color, label=name)
    ax.set(xlabel="Eklenen Gauss gürültüsünün std'si ([0, 1] ölçeği)",
           ylabel="Test doğruluğu", title="Gürültüye dayanıklılık – Özel CNN")
    ax.legend(loc="lower left")
    savefig(fig, MODULE, "denoise_robustness")


def main() -> None:
    """Gürültü düzeyini ölçer, filtreli Özel CNN'leri eğitir ve sonuçları kaydeder."""
    set_seed()
    t0 = time.time()
    splits = load_splits()
    x_test, y_test = splits["test"][0], splits["test"][1].numpy()

    sig = noise_sigma(splits["train"][0])
    print(f"Tahmini gürültü std'si: medyan {np.median(sig):.4f}, "
          f"%95 yüzdelik {np.percentile(sig, 95):.4f}", flush=True)
    plot_examples(x_test)

    results, probs, robust = {}, {}, {}
    for name, fn in FILTERS.items():
        filtered = {s: (apply_uint8(x, fn), y) for s, (x, y) in splits.items()}
        train_loader, val_loader, test_loader = make_loaders(filtered)
        mean, std = channel_stats(filtered["train"][0])
        model = CustomCNN(mean, std)
        if fn is None:
            # Ana hattın (run.py) kaydedilmiş modeli: rapordaki sonuçlarla aynı
            model.load_state_dict(torch.load(MODELS_DIR / "custom_cnn.pt", map_location="cpu"))
            model.to(DEVICE)
            chosen = int(pd.read_csv(OUT / "history_custom_cnn.csv")["val_acc"].idxmax()) + 1
        else:
            print(f"Özel CNN eğitimi – {name}…", flush=True)
            set_seed()
            hist = train_model(model, train_loader, val_loader, epochs=30, lr=2e-3, name=name)
            chosen = int(pd.DataFrame(hist)["val_acc"].idxmax()) + 1
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODELS_DIR / f"custom_cnn_{fn.__name__}.pt")
        p_val, y_val = predict_proba(model, val_loader)
        probs[name], _ = predict_proba(model, test_loader)
        results[name] = {"Doğrulama doğruluğu": float((p_val.argmax(1) == y_val).mean()),
                         **metrics(y_test, probs[name]), "Seçilen epok": chosen}
        robust[name] = {f"{s:g}": noisy_accuracy(model, x_test, y_test, fn, s)
                        for s in NOISE_LEVELS}
        print(f"  {name}: test Top-1 {results[name]['Top-1 doğruluk']:.4f}; "
              f"gürültüyle {robust[name]}", flush=True)

    table = pd.DataFrame(results).T
    for name in FILTERS:
        if name == "Filtresiz":
            table.loc[name, ["yalnız filtresiz doğru", "yalnız filtreli doğru", "McNemar p"]] = np.nan
            continue
        b01, b10, p = mcnemar_vs_base(y_test, probs["Filtresiz"], probs[name])
        table.loc[name, ["yalnız filtresiz doğru", "yalnız filtreli doğru", "McNemar p"]] = \
            [b01, b10, p]
    save_table(table, "denoise_comparison")

    rob = pd.DataFrame(robust).T
    save_table(rob, "denoise_robustness")
    plot_robustness(rob)

    save_table(pd.DataFrame({"Tahmini gürültü std'si ([0, 1])": {
        "medyan": np.median(sig), "ortalama": sig.mean(),
        "%95 yüzdelik": np.percentile(sig, 95), "en büyük": sig.max(),
        "örnek sayısı": len(sig)}}), "noise_level")
    print(f"Bitti: {time.time() - t0:.0f} sn.")


if __name__ == "__main__":
    main()
