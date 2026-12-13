# Yapay Zeka Ödevi – Altı Problem Türünde Uçtan Uca Modelleme

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Veri

```bash
.venv/bin/python -m src.download_all          # tüm veri setleri
.venv/bin/python -m src.download_all m3 m4    # yalnızca seçilen modüller
```

Veri setlerinin ayrıntıları için: [data/README.md](data/README.md)

## Yapı

```
src/
  common/            ortak ayarlar (SEED, klasör yolları)
  m1_signal/         EKG sinyal sınıflandırma (MIT-BIH)
  m2_image/          kan hücresi görüntü sınıflandırma (BloodMNIST)
  m3_classification/ tablo sınıflandırma (Bank Marketing)
  m4_regression/     tablo regresyon (Ames Housing)
  m5_timeseries/     elektrik yükü tahmini (OPSD + Open-Meteo)
  m6_panel/          panel veri analizi (Dünya Bankası WDI)
outputs/             üretilen grafik ve tablolar
report/              teknik rapor
```

## Çalıştırma

Her modül bağımsız çalışır; tablolar `outputs/tables/<modül>/`, grafikler
`outputs/figures/<modül>/`, günlükler `outputs/logs/` altına yazılır.

```bash
.venv/bin/python -m src.m1_signal.run           # ~18 dk
.venv/bin/python -m src.m2_image.run            # ~32 dk (Apple GPU/MPS)
.venv/bin/python -m src.m3_classification.run   # ~6 dk
.venv/bin/python -m src.m4_regression.run       # ~10 dk
.venv/bin/python -m src.m5_timeseries.run       # ~4 dk
.venv/bin/python -m src.m6_panel.run            # ~10 sn
```

## Rapor

```bash
.venv/bin/python -m report.build_report         # → report/rapor_iskeleti.docx
.venv/bin/python -m report.build_report --taslak  # → report/rapor_taslak.docx (yorum taslaklarıyla)
```

Betik `outputs/` altındaki tablo ve şekilleri okuyup Word belgesine yerleştirir,
böylece rapordaki sayılar her zaman son çalıştırmayla aynıdır. Belge yeniden
üretilince Word'de yapılan değişikliklerin üzerine yazılır: düzenlemeye
başlamadan önce farklı bir adla kaydedin.

## Testler

```bash
.venv/bin/python -m pytest tests -q   # ~5 sn
```

- `tests/test_leakage.py`: Veri sızıntısı testleri. Her testte test (gelecek)
  tarafındaki veri bozulur ve eğitimde öğrenilen hiçbir şeyin değişmediği kontrol
  edilir. Kapsam:
  - M1: hasta-arası DS1/DS2 ve doğrulama bölmesi
  - M2: normalizasyon istatistikleri
  - M3: SMOTE yalnızca `fit` sırasında uygulanıyor
  - M5: TimeSeriesSplit katları ve geleceğe bakmayan pencereler
  - M6: zamana göre bölme, genişleyen CV ve ülke ortalamaları
- `tests/test_reproducibility.py`: Tohum sabitlemenin aynı sonucu verdiğini kontrol eder.
- `tests/test_report_format.py`: Rapordaki Türkçe sayı biçimini kontrol eder.

Ham veri gerektiren testler, veri indirilmemişse atlanır.
