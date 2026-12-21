# Ödev 1 — Maaş Tahmini

`Salary_Data.csv` · notebook: `maas_tahmini.ipynb`

## Adımlar

1. **Temizlik**
   - Eksik satırlar silindi.
   - `Education Level` yazımları birleştirildi (`Bachelor's Degree` → `Bachelor`, `phD` → `PhD`).
   - IQR dışı ve 15.000 altı maaşlar atıldı.
2. **Özellikler**
   - `exp_sq`: deneyimin karesi
   - `domain`: unvandan çıkarılan iş alanı (Data, Engineering, Sales, Marketing, HR, Finance, Product, Operations)
   - `is_senior` / `is_junior`
   - Eğitim için sıralı kodlama (`OrdinalEncoder`)
   - Nadir unvanları gruplayan one-hot kodlama
3. **Hedef dönüşümü:** `log1p(Salary)` (`TransformedTargetRegressor`)
4. **Modeller:** Ridge, KNN, Extra Trees, HistGradientBoosting. HistGradientBoosting için `RandomizedSearchCV` ile 20 kombinasyon denendi.
5. **Sağlamlık:** Tekrar eden satırlar silinerek bütün modeller yeniden karşılaştırıldı.

## Sonuçlar

Test bölmesi: `test_size=0.2, random_state=42` (dersle aynı)

| Model | R² | MAE | RMSE |
|---|---|---|---|
| Ders modeli (LinearRegression) | 0.666 | 24.448 | 30.881 |
| Ridge (log) | 0.853 | 14.039 | 20.046 |
| HistGradientBoosting (log) | 0.976 | 4.599 | 8.140 |
| KNN k=7 (log) | 0.978 | 2.814 | 7.740 |
| HistGradientBoosting, ayarlı (log) | 0.982 | 2.762 | 7.018 |
| **ExtraTrees (log)** | **0.986** | **2.259** | **6.244** |

- ExtraTrees için 5 katlı CV: **0.981 ± 0.005**
- Tekrarsız veride (1.782 satır): ders modeli 0.683, Ridge 0.813, HistGradientBoosting 0.908, **ExtraTrees 0.913**
