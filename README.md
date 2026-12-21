# Makine Öğrenmesi Ödevleri

**Öğrenci:** Ayşe Kılıç (439208)

Dersteki iki temel modeli ([03.11.2026-class](https://github.com/mustafagurbuz06/03.11.2026-class) ve [mlops-workflow](https://github.com/mustafagurbuz06/mlops-workflow)) geliştirdim.

## Özet

**Ödev 1 – Maaş tahmini** → [`odev1-maas-tahmini/`](odev1-maas-tahmini/)
- Ders modeli: Linear Regression, test R² = 0.666
- Benim modelim: Extra Trees (log hedef), test R² = **0.986**, 5-fold CV = 0.981

**Ödev 2 – Banka kampanyası + MLOps** → [`odev2-banka-mlops/`](odev2-banka-mlops/)
- Ders modeli: Logistic Regression (class_weight), test F1 = 0.211, ROC-AUC = 0.661
- Benim modelim: HistGradientBoosting + RandomUnderSampler, test F1 = **0.269**, ROC-AUC = **0.666**
- Flask API + Docker ile servis

## Ortam

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r odev2-banka-mlops/requirements.txt
```
