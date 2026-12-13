# Veri Setleri

Tüm veriler `python -m src.download_all` komutuyla kaynağından indirilir ve
`data/raw/<modül>/` altına yazılır. Ham veriler repoya eklenmez (`.gitignore`).
Hiçbiri hesap ya da API anahtarı gerektirmez.

| Modül | Veri seti | Kaynak | Boyut | Görev |
|---|---|---|---|---|
| m1 Sinyal | MIT-BIH Aritmi Veritabanı | PhysioNet (`wfdb`) | 48 kayıt × 30 dk, 360 Hz, 2 kanal (MLII, V5); 90 MB | Kalp atımı sınıflandırma (AAMI sınıfları) |
| m2 Görüntü | BloodMNIST 64×64 | MedMNIST v2 (Zenodo) | 17.092 RGB görüntü, 8 sınıf; 149 MB | Kan hücresi sınıflandırma |
| m3 Sınıflandırma | Bank Marketing | UCI (id 222) | 45.211 satır × 16 öznitelik | Vadeli mevduat açılır mı? (yes/no) |
| m4 Regresyon | Ames Housing | OpenML (id 42165) | 1.460 satır × 79 öznitelik | `SalePrice` tahmini |
| m5 Zaman serisi | Almanya ulusal elektrik yükü + sıcaklık | Open Power System Data (ENTSO-E) + Open-Meteo | 50.400 saat (2015-01-01 – 2020-09-30); 2.100 gün sıcaklık × 5 şehir | Elektrik tüketimi tahmini |
| m6 Panel | Dünya Kalkınma Göstergeleri | Dünya Bankası (`wbgapi`) | 38 OECD ülkesi × 2000–2023 = 912 gözlem × 12 gösterge | Makroekonomik belirleyiciler |

## Modül notları

**m1 – MIT-BIH.** 109.494 etiketli atım. AAMI EC57 gruplarına göre dağılım:
N 90.631 · S 2.781 · V 7.236 · F 803 · Q 8.043. Dağılım çok dengesiz.
Q grubunun büyük kısmı kalp pili (pacemaker) atımlarıdır. AAMI önerisine
göre pacemaker'lı 4 kayıt (102, 104, 107, 217) analizden çıkarılır. Aynı
hastanın atımları hem train hem teste düşmemelidir. Bunun için de Chazal
(2004) DS1/DS2 hasta bazlı ayrımı kullanılacak.

**m2 – BloodMNIST.** Resmi ayrım: train 11.959 / val 1.712 / test 3.421.
Sınıflar orta düzeyde dengesiz (en az: bazofil 852, en çok: nötrofil 2.330).
Segmentasyon maskesi yoktur. Bu yüzden IoU/Dice metrikleri uygulanamaz,
raporda gerekçesiyle belirtilmiştir.

**m3 – Bank Marketing.** Pozitif sınıf oranı %11,7. Eksik değerler:
`job` 288, `education` 1.857, `contact` 13.020, `poutcome` 36.959.
`poutcome` boşlukları yapısaldır (müşteriyle önceden görüşülmemiş,
`pdays = -1`). Bu yüzden ayrı bir kategori olarak kodlanacak.
`duration` görüşme bitmeden bilinemediği için modelden çıkarılacak
(veri sızıntısı).

**m4 – Ames Housing.** 43 kategorik, 38 sayısal sütun. 19 sütunda
eksik değer var. `PoolQC`, `Alley`, `Fence` gibi sütunlardaki boşlukların
çoğu "yok" anlamına gelir. `SalePrice` çarpıklığı 1,88'dir; log dönüşümü
sonrası 0,12'ye düşer.

**m5 – Elektrik yükü.** Saatlik seride yalnızca 1 eksik değer var
(UTC sınır saati). Ortalama yük 55.492 MW, aralık 31.307–77.549 MW.
Günlük seriye toplanacak; dışsal değişken olarak 5 şehrin (Berlin,
Hamburg, Münih, Köln, Frankfurt) ortalama sıcaklığı kullanılacak.
Türkiye verisi (EPİAŞ) hesap gerektirdiği için bu kaynak seçildi.

**m6 – WDI paneli.** Panel satır bazında dengelidir (38 × 24).
Eksik değerler: `secondary_enrollment` %9,2, `fdi_gdp` %0,2.
Bu eksikler ülke içinde doğrusal interpolasyonla doldurulacak.

## Atıflar

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol 20(3):45-50, 2001.
  Goldberger AL ve ark. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23):e215–e220, 2000.
- Yang J ve ark. *MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification.* Scientific Data 10, 41, 2023.
  Acevedo A ve ark. *A dataset of microscopic peripheral blood cell images for development of automatic recognition systems.* Data in Brief 30, 2020.
- Moro S, Cortez P, Rita P. *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems 62:22-31, 2014.
- De Cock D. *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.* Journal of Statistics Education 19(3), 2011.
- Open Power System Data. *Data Package Time series*, sürüm 2020-10-06. https://doi.org/10.25832/time_series/2020-10-06
  Zippenfenig P. *Open-Meteo.com Weather API*, ERA5 yeniden analiz verisi (Hersbach ve ark., 2020).
- The World Bank. *World Development Indicators.* https://databank.worldbank.org/source/world-development-indicators
