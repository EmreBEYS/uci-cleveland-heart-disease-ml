# UCI Cleveland Heart Disease Classification

Cleveland veri setiyle (n=303) kalp hastalığı varlığını tahmin eden, değerlendirme tarafı titiz tutulmuş bir sınıflandırma projesi. Hedef ikili: `num > 0` hasta, `num = 0` sağlıklı.

> Eğitim/araştırma amaçlıdır, tıbbi cihaz değildir.

## Sonuçlar

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.855 | 0.919 |
| Random Forest | 0.838 | 0.914 |
| SVC | 0.845 | 0.902 |
| Gradient Boosting | 0.799 | 0.882 |

(5-fold stratified CV, baseline.) Nested CV ile hiperparametre tuning skoru anlamlı artırmadı; en iyi model sade ve güçlü regülarize edilmiş Logistic Regression (C=0.1).

**Literatürdeki tipik eksiklere karşı eklenenler** (`heart_advanced.py`):

- Veri sızıntısı yok: tüm ön işleme pipeline içinde, her fold'da yeniden fit ediliyor.
- Dummy baseline (AUC 0.495) ve %95 bootstrap güven aralığı: LogReg AUC 0.918 [0.885, 0.948].
- LogReg ile RF arasındaki fark anlamlı değil (Nadeau-Bengio düzeltmeli t-testi, p = 0.80).
- Kalibrasyon (Brier, ECE, güvenilirlik eğrisi) ve karar eğrisi.
- Eşik analizi: 0.5'te duyarlılık 0.81 / özgüllük 0.91; eşik 0.30'da duyarlılık 0.91 / özgüllük 0.68.
- Cinsiyete göre alt grup analizi (kadınlarda 0.5 eşiğinde duyarlılık daha düşük: 0.72 vs 0.82).
- Dış doğrulama (Cleveland'da eğit, diğer merkezlerde test et): Hungarian AUC 0.896, VA 0.716, Switzerland 0.753. Model başka popülasyonlara aynı performansla taşınmıyor.

## Yapı

```
data/raw/            UCI ham dosyalar (Cleveland, Hungarian, VA, Switzerland)
heart_baseline.py    EDA + baseline modeller
heart_viz.py         Grafikler ve feature importance
heart_tuning.py      Nested CV ile hiperparametre tuning
heart_advanced.py    CI, anlamlılık testi, kalibrasyon, eşik, alt grup, dış doğrulama
heart_final.py       Final modeli eğitir ve kaydeder
predict_example.py   Kayıtlı modelle örnek tahmin
figures/             Üretilen grafikler
model/               heart_logreg.joblib + model_card.json
```

## Çalıştırma

```powershell
pip install -r requirements.txt
python heart_baseline.py
python heart_viz.py
python heart_tuning.py
python heart_advanced.py
python heart_final.py
python predict_example.py
```

Veri kaynağı: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

## Yol haritası

- [x] Veri kurulumu ve EDA
- [x] Sızıntısız ön işleme pipeline'ları
- [x] Baseline modeller ve nested CV ile tuning
- [x] Sigmoid kalibrasyon, güvenilirlik eğrisi, Brier / ECE
- [x] Eşik analizi, alt grup analizi, dış doğrulama
- [ ] SHAP ile açıklanabilirlik
- [ ] XGBoost ve isotonic kalibrasyon
- [ ] Çoklu sınıf (0-4) / ordinal modelleme

İlk planlama notları: [docs/PLAN.md](docs/PLAN.md).

## Sınırlılıklar

Cleveland veri seti küçüktür (n=303) ve güncel ya da çeşitli klinik popülasyonları temsil etmeyebilir. Dış doğrulama sonuçları performansın başka merkezlerde belirgin düştüğünü gösteriyor. Sonuçlar klinik etkinlik kanıtı değildir.

## Lisans

MIT, bkz. [LICENSE](LICENSE).
