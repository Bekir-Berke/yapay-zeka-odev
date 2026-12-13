"""Modül 2 modelleri, eğitim döngüsü ve Grad-CAM.

1. Özel 2D-CNN (sıfırdan): 4 blok × (Conv-BN-ReLU ×2 + MaxPool), GAP, dropout.
2. Transfer öğrenme: ImageNet ön eğitimli EfficientNet-B0; sınıflandırıcı katmanı
   8 sınıfa değiştirilir, bütün ağ ince ayarlanır (omurga için küçük, yeni baş
   için büyük öğrenme oranı – ayrımlı öğrenme oranı).
Model seçimi (erken durdurma) yalnızca resmî doğrulama setiyle yapılır.
"""
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.common.config import SEED
from src.m2_image.preprocess import IMAGENET_MEAN, IMAGENET_STD, Preprocess

N_CLASSES = 8
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def conv_block(c_in, c_out):
    """İki Conv-BN-ReLU katmanı ve MaxPool(2)'den oluşan VGG tarzı blok."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d(2))


class CustomCNN(nn.Module):
    """Sıfırdan eğitilen 4 bloklu CNN; normalizasyon katmanı modelin içindedir."""
    def __init__(self, mean, std):
        super().__init__()
        self.pre = Preprocess(mean, std)
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64),
                                      conv_block(64, 128), conv_block(128, 256))   # 64 → 4 px
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(256, N_CLASSES))

    def forward(self, x):
        """Ön işleme → öznitelik blokları → sınıflandırıcı."""
        return self.head(self.features(self.pre(x)))

    @property
    def cam_layer(self):
        """Grad-CAM için hedef katman: son bloğun MaxPool öncesi ReLU çıktısı."""
        return self.features[-1][5]           # son bloktaki ikinci ReLU, MaxPool öncesi (8×8)

    def param_groups(self, lr):
        """Tüm parametreler için tek öğrenme oranlı optimizer grubu."""
        return [{"params": self.parameters(), "lr": lr}]


class TransferNet(nn.Module):
    """ImageNet ağırlıklı EfficientNet-B0; sınıflandırıcı 8 sınıfa göre değiştirildi."""
    def __init__(self, size: int = 128):
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, N_CLASSES))
        self.pre = Preprocess(IMAGENET_MEAN, IMAGENET_STD, size=size)
        self.net = net

    def forward(self, x):
        """Görüntüyü yeniden boyutlandırıp ImageNet istatistikleriyle normalize eder, ağa verir."""
        return self.net(self.pre(x))

    @property
    def cam_layer(self):
        """Grad-CAM için hedef katman: son 1×1 Conv-BN-SiLU bloğu."""
        return self.net.features[-1]          # son 1×1 Conv-BN-SiLU (128 px girdide 4×4)

    def param_groups(self, lr):
        """Önceden eğitilmiş gövdeye 10 kat küçük öğrenme oranı (ayırt edici ince ayar)."""
        return [{"params": self.net.features.parameters(), "lr": lr / 10},
                {"params": self.net.classifier.parameters(), "lr": lr}]


# --------------------------------------------------------------------------- #
# Eğitim ve değerlendirme
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_proba(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """Bir DataLoader üzerindeki softmax olasılıklarını ve gerçek etiketleri döndürür."""
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(torch.softmax(model(x.to(DEVICE)), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def train_model(model, train_loader, val_loader, epochs: int, lr: float,
                weight_decay: float = 1e-4, patience: int | None = None, name: str = ""):
    """AdamW + OneCycle öğrenme oranı; doğrulama doğruluğuna göre en iyi epok saklanır.

    OneCycle takvimi öğrenme oranını sonda sıfıra yakın indirir; erken durdurma bu
    takvimi yarıda keser (yüksek oranda kalınır). Bu yüzden varsayılan olarak
    takvim tamamlanır (patience=None) ve yalnızca en iyi doğrulama epoku saklanır."""
    torch.manual_seed(SEED)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.param_groups(lr), weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in opt.param_groups],
        total_steps=epochs * len(train_loader), pct_start=0.15)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, wait, history = -1.0, None, 0, []
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            n += len(y)
        p, yv = predict_proba(model, val_loader)
        val_acc = float((p.argmax(1) == yv).mean())
        val_loss = float(-np.log(p[np.arange(len(yv)), yv] + 1e-12).mean())
        history.append({"epoch": epoch + 1, "train_loss": total / n, "train_acc": correct / n,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"    {name} epok {epoch + 1:2d}: eğitim kaybı {total / n:.4f}, "
              f"doğrulama doğruluğu {val_acc:.4f} ({time.time() - t0:.0f} sn)", flush=True)
        if val_acc > best:
            best, wait = val_acc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if patience is not None and wait >= patience:
                break
    model.load_state_dict(best_state)
    return history


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #
class GradCAM:
    """Grad-CAM (Selvaraju vd., 2017):
        α_k = (1/Z) Σ_ij ∂y_c/∂A_k(i,j),   L_c = ReLU( Σ_k α_k A_k ).
    Isı haritası girdi boyutuna çift doğrusal büyütülür ve [0, 1]'e ölçeklenir."""

    def __init__(self, model):
        self.model = model
        self.acts = self.grads = None
        layer = model.cam_layer
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x: torch.Tensor, target: torch.Tensor | None = None) -> np.ndarray:
        self.model.eval()
        x = x.to(DEVICE).requires_grad_(True)
        out = self.model(x)
        target = out.argmax(1) if target is None else target.to(DEVICE)
        self.model.zero_grad()
        out.gather(1, target.view(-1, 1)).sum().backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)
        flat = cam.flatten(1)
        lo, hi = flat.min(1)[0].view(-1, 1, 1), flat.max(1)[0].view(-1, 1, 1)
        return ((cam - lo) / (hi - lo + 1e-8)).detach().cpu().numpy()
