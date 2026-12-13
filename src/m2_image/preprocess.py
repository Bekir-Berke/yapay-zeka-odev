"""Modül 2 ön işleme: [0, 1] normalizasyon, kanal standardizasyonu, yeniden
boyutlandırma ve veri artırma (yalnızca eğitim).

- Görüntüler uint8 (64×64×3) gelir → float [0, 1] (÷255).
- Kanal standardizasyonu:
    * Özel CNN: ortalama/std yalnızca EĞİTİM görüntülerinden hesaplanır.
    * Transfer öğrenme: ön eğitimin beklediği ImageNet ortalama/std'si.
- Yeniden boyutlandırma: transfer modeli için 64 → 128 (çift doğrusal). ImageNet
  ağları 224 px'te eğitildi; çok küçük girdide son öznitelik haritası 2×2'ye
  iner. 128, doğruluk ile M2 üzerindeki eğitim süresi arasında bir uzlaşmadır.
- Ön işleme modelin ilk katmanı olarak uygulanır; böylece Grad-CAM ve
  örtme testleri doğrudan [0, 1] görüntü üzerinde çalışır.
- Artırma: kan hücresi görüntülerinde yön anlamsızdır → yatay/dikey çevirme ve
  90° döndürme; boyama farklılıkları için hafif renk oynaması; ölçek için küçük
  rastgele kırpma. Doğrulama/test görüntülerine artırma uygulanmaz.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.common.config import SEED
from src.m2_image.data import load

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_splits() -> dict:
    """Train/val/test bölmelerini (N, 3, H, W) uint8 tensör ve etiket olarak yükler."""
    raw = load()
    out = {}
    for split in ("train", "val", "test"):
        x = torch.from_numpy(raw[f"{split}_images"]).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        y = torch.from_numpy(raw[f"{split}_labels"].ravel()).long()
        out[split] = (x, y)
    return out


def channel_stats(x_uint8: torch.Tensor):
    """Kanal ortalaması ve std'si; yalnızca eğitim görüntüleriyle çağrılır (sızıntı yok)."""
    x = x_uint8.float() / 255
    return tuple(x.mean(dim=(0, 2, 3)).tolist()), tuple(x.std(dim=(0, 2, 3)).tolist())


class Preprocess(nn.Module):
    """[0, 1] görüntü → (isteğe bağlı) yeniden boyutlandırma → kanal standardizasyonu."""

    def __init__(self, mean, std, size: int | None = None):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.size = size

    def forward(self, x):
        """Gerekirse yeniden boyutlandırır, ardından kanal bazında standartlaştırır."""
        if self.size is not None and x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False, antialias=False)
        return (x - self.mean) / self.std


class RandomRot90(nn.Module):
    """Rastgele 0/90/180/270° döndürme (hücre görüntülerinde yön bilgisi yoktur)."""
    def forward(self, x):
        """Görüntüyü rastgele bir 90°'nin katı kadar döndürür."""
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(-2, -1))


def train_augmentation() -> v2.Compose:
    """Yalnızca eğitimde kullanılan veri artırma: kırpma, çevirme, döndürme, renk oynaması."""
    return v2.Compose([
        v2.RandomResizedCrop(64, scale=(0.85, 1.0), ratio=(0.9, 1.1), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        RandomRot90(),
        v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
    ])


class ImageDataset(Dataset):
    """uint8 görüntüleri [0, 1] float'a çeviren, istenirse artırma uygulayan veri kümesi."""
    def __init__(self, x_uint8, y, augment: bool):
        self.x, self.y = x_uint8, y
        self.transform = train_augmentation() if augment else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i]
        if self.transform is not None:
            img = self.transform(img)
        return img.float() / 255, self.y[i]


def make_loaders(splits, batch_size: int = 128):
    """Tohumlu karıştırmalı eğitim yükleyicisi ile artırmasız val/test yükleyicileri."""
    gen = torch.Generator().manual_seed(SEED)
    train = DataLoader(ImageDataset(*splits["train"], augment=True), batch_size=batch_size,
                       shuffle=True, generator=gen, num_workers=4,
                       persistent_workers=True)
    val = DataLoader(ImageDataset(*splits["val"], augment=False), batch_size=256)
    test = DataLoader(ImageDataset(*splits["test"], augment=False), batch_size=256)
    return train, val, test


def class_counts(splits) -> dict:
    """Her bölmedeki sınıf başına görüntü sayısı."""
    return {s: np.bincount(y.numpy(), minlength=8) for s, (_, y) in splits.items()}
