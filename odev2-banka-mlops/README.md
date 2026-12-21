# Ödev 2 — Banka Pazarlama: Sınıflandırma + MLOps

`data/bank-additional-full.csv` · notebook: `banka_mlops.ipynb`

Müşteri aranmadan önce vadeli mevduata abone olup olmayacağı tahmin ediliyor. Veride %89 "hayır", %11 "evet" var.

## Yaklaşım

- **Bölme:** Dersle aynı, zaman sırasına göre. %70 eğitim, %15 test, %15 canlı dönem. `duration` kullanılmadı.
- **Özellikler** (`api/preprocessing.py`):
  - `never_contacted` (pdays = 999)
  - `age_group`
  - `many_calls` (campaign > 3)
  - Zamanla kayan 5 makroekonomik sütun çıkarıldı.
- **Dengesizlik:** `imblearn` pipeline'ında RandomUnderSampler ve SMOTE karşılaştırıldı. Örnekleme yalnızca eğitimde uygulanıyor.
- **Modeller:** Logistic Regression, Extra Trees, HistGradientBoosting. Her biri iki örnekleyiciyle, makro sütunlarla ve makro sütunlar olmadan denendi (12 kombinasyon).
- **Eşik:** Test döneminde **recall ≥ %60** sağlayan en yüksek eşik seçildi (0.472). Hedef, abonelerin en az %60'ına ulaşmak.
- **Servis:** Flask + gunicorn, Docker.
- **İzleme:** Canlı dönem performansı, etiket kayması ve PSI ile girdi drift'i.

## Sonuçlar (test dönemi, eşik 0.5)

| Model | F1 | ROC-AUC |
|---|---|---|
| Ders modeli: LogReg (class_weight) | 0.211 | 0.661 |
| LogReg + under | 0.266 | 0.651 |
| ExtraTrees + under | 0.239 | 0.658 |
| HistGB + SMOTE | 0.140 | 0.633 |
| HistGB + under + makro | 0.193 | 0.512 |
| **HistGB + under (final)** | **0.269** | **0.666** |

Final modelin eşik karşılaştırması:

| Eşik | F1 | Precision | Recall | Aranan müşteri |
|---|---|---|---|---|
| 0.50 | 0.269 | 0.181 | 0.518 | %30 |
| 0.698 (F1-maks) | 0.297 | 0.244 | 0.380 | %17 |
| **0.472 (recall ≥ %60)** | 0.248 | 0.156 | **0.600** | %41 |

**Canlı dönem:**
- ROC-AUC: ders modeli 0.563, final model **0.599**
- Seçilen eşikte recall: **0.72**
- Abone oranı %6'dan %38'e çıkıyor (etiket kayması). Model yeniden eğitilmeli.

## API

Endpoint'ler:
- `GET /health`: durum, model adı ve eşik
- `POST /predict`: tek bir müşteri (JSON nesnesi) ya da müşteri listesi alır, `{"subscribe": true/false, "probability": ...}` döner. Eksik alan varsa 400 döner, her tahmin loglanır.

### Docker

```bash
docker build -t banka-api ./api
docker run --rm -p 5000:5000 -v "${PWD}/logs:/logs" banka-api
```

### Docker olmadan

```bash
cd api
pip install -r requirements.txt
python app.py
```

### Örnek istek

```bash
curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d '{"age": 30, "job": "student", "marital": "single", "education": "university.degree", "default": "no", "housing": "no", "loan": "no", "contact": "cellular", "month": "oct", "day_of_week": "mon", "campaign": 1, "pdays": 6, "previous": 1, "poutcome": "success", "emp.var.rate": -3.4, "cons.price.idx": 92.4, "cons.conf.idx": -29.8, "euribor3m": 0.7, "nr.employed": 5017.5}'
```

## Klasör

```
odev2-banka-mlops/
├── banka_mlops.ipynb
├── requirements.txt
├── data/bank-additional-full.csv
└── api/
    ├── app.py              Flask uygulaması
    ├── preprocessing.py    ortak özellik dönüşümü
    ├── model.joblib        kaydedilmiş pipeline
    ├── config.json         eşik + giriş sütunları
    ├── train_profile.json  drift takibi için eğitim dağılımı
    ├── requirements.txt
    └── Dockerfile
```
