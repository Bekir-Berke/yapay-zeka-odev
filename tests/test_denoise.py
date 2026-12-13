"""M2 gürültü azaltma filtrelerinin temel özellikleri."""
import torch

from src.m2_image.denoise_experiment import apply_uint8, gauss, median3


def test_filters_keep_constant_image():
    """Sabit renkli bir görüntü iki filtreden de değişmeden çıkar."""
    x = torch.full((2, 3, 16, 16), 0.4)
    assert torch.allclose(median3(x), x)
    assert torch.allclose(gauss(x), x, atol=1e-6)


def test_median_removes_impulse_noise():
    """Tek piksellik dürtü (tuz-biber) gürültüsünü 3×3 medyan tamamen siler."""
    x = torch.full((1, 3, 16, 16), 0.4)
    noisy = x.clone()
    noisy[0, :, 5, 9] = 1.0
    noisy[0, :, 12, 2] = 0.0
    assert torch.allclose(median3(noisy), x)


def test_filter_is_per_image():
    """Filtre görüntü başına çalışır: bir görüntünün sonucu partideki diğerlerine bağlı değildir."""
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(4, 3, 16, 16, generator=g) * 255).to(torch.uint8)
    alone = apply_uint8(x[:1], median3)
    together = apply_uint8(x, median3)[:1]
    assert torch.equal(alone, together)
