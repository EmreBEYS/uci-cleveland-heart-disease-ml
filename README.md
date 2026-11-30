# UCI Cleveland Heart Disease Classification

Cleveland veri setiyle (n=303) kalp hastalığı varlığını tahmin eden, değerlendirme tarafı titiz tutulmuş bir sınıflandırma projesi. Hedef ikili: `num > 0` hasta, `num = 0` sağlıklı. Her yöntemin **neden** seçildiği ve sonucu: [docs/METHODS.md](docs/METHODS.md).

> Eğitim/araştırma amaçlıdır, tıbbi cihaz değildir.

## Ana bulgular

| Model | ROC-AUC (OOF, %95 CI) | Brier | ECE |
|---|---|---|---|
| **Logistic Regression (C=0.1)** | **0.918 [0.885, 0.947]** | 0.115 | 0.072 |
| Random Forest | 0.917 [0.884, 0.946] | 0.122 | 0.078 |
| XGBoost (tuned) | 0.910 [0.876, 0.940] | 0.117 | 0.053 |
| SVC (rbf) | 0.913 [0.878, 0.943] | 0.116 | 0.040 |
| Dummy (prior) | 0.495 | 0.248 | 0.000 |

- **Modeller ayırt edilemiyor.** Düzeltilmiş (Nadeau-Bengio) t-testi + Holm: tüm çiftlerde p ≥ 0.57 (düzeltmeli p = 1.0). Nested CV ile tuning de skoru anlamlı artırmadı; en sade model (LogReg) seçildi.
- **Eşik nested CV ile seçildi** (iyimser değil): eşik 0.50 → duyarlılık 0.80 / özgüllük 0.89; tarama eşiği ≈0.30 → duyarlılık 0.89 / özgüllük 0.70.
- **Cinsiyet farkı:** kadınlarda duyarlılık 0.72 vs erkeklerde 0.82 (eşik 0.50). Cinsiyete özel eşik farkı 0.10 → 0.03'e indiriyor, ama kadınlarda özgüllük bedeli var ve tahmin ~25 hasta kadına dayanıyor.
- **Özellik sadeleştirme kayıpsız:** `chol`, `fbs`, `trestbps` çıkarınca AUC 0.915 → 0.916 (p=0.89). `thalach/(220−yaş)` oranı kazanç getirmedi.
- **SHAP ve permutation importance hemfikir** (Spearman 0.93–0.98): en etkili `ca`, `cp`, `thal`; `age`, `fbs`, `chol`, `trestbps` neredeyse katkısız.
- **Kalibrasyon:** küçük veride sigmoid, isotonic'ten güvenli (isotonic log loss'u bozuyor).
- **Dış doğrulama (adil karşılaştırma, 10 ortak özellik):** Hungarian AUC 0.88 (merkez-içi 0.90, yani model taşınıyor); VA 0.74 ve Switzerland 0.75, ama bu merkezlerin kendi içinde de AUC 0.69 / 0.64. Düşüş büyük ölçüde veri kalitesi ve prevalans kayması (Switzerland %93 hasta); **AUC kısmen korunuyor, olasılık kalibrasyonu korunmuyor** (kesişim düzeltmesi Switzerland Brier'ini 0.19 → 0.06 yapıyor).
- **Ordinal (0–4):** OrderedLogit QWK 0.68, çok sınıflı 0.59; ama ordinal bilgi binary AUC'yi artırmıyor ve şiddet derecelendirmesi güvenilir değil (sınıf 4'te n=13).

Veri sızıntısı yok: tüm ön işleme pipeline içinde, her fold'da yeniden fit ediliyor.

## Yapı

```
src/                 data.py (yükleme), preprocessing.py (pipeline'lar), evaluation.py (OOF, CI, ECE, t-testi),
                     ordinal.py (ordinal modeller), validation.py (girdi doğrulaması)
heart_baseline.py    EDA + baseline modeller
heart_viz.py         EDA grafikleri ve feature importance
heart_tuning.py      Nested CV ile hiperparametre tuning
heart_advanced.py    CI, anlamlılık testi, kalibrasyon, karar eğrisi, hızlı dış doğrulama
heart_threshold.py   Tüm metrikler, nested eşik, cinsiyete özel eşik, özellik seti karşılaştırması
heart_models.py      XGBoost, sigmoid/isotonic, tüm model çiftleri için t-testi
heart_explain.py     SHAP + permutation importance
heart_external.py    Adil dış doğrulama, leave-one-site-out, merkez farkı analizi
heart_ordinal.py     0–4 ordinal/çok sınıflı modeller
heart_final.py       Final modeli eğitir, model_card.json yazar
run_all.py           Hepsini sırayla çalıştırır + pytest
app.py               Streamlit demo
predict_example.py   Kayıtlı modelle örnek tahmin
tests/               pytest testleri
notebooks/           analysis.ipynb (bulguların baştan sona anlatımı)
results/             Tüm sayısal çıktılar (csv/json)
figures/             Grafikler
model/               heart_logreg.joblib + model_card.json
docs/                METHODS.md (yöntem gerekçeleri), SPRINTS.md, PLAN.md
```

## Çalıştırma

```powershell
pip install -r requirements.txt
python run_all.py            # tüm sonuçları yeniden üretir (~5 dk) ve testleri çalıştırır
streamlit run app.py         # demo
```

Geliştirme: `pip install -r requirements-dev.txt`, ardından `ruff check .` ve `pytest`. CI (`.github/workflows/ci.yml`) her push'ta ikisini çalıştırır.

Demo: hasta bilgisi girilir; olasılık, iki eşikte karar ve SHAP açıklaması gösterilir. Geçersiz kodlar (örn. `cp=9`) hata, tipik aralık dışı değerler uyarı verir.

Veri kaynağı: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease). Yalnızca `processed.*.data` dosyaları kullanılır; diğer ham dosyalar `.gitignore`'dadır.

## Yol haritası

- [x] Veri kurulumu ve EDA
- [x] Sızıntısız ön işleme pipeline'ları
- [x] Baseline modeller ve nested CV ile tuning
- [x] Sigmoid ve isotonic kalibrasyon, güvenilirlik eğrisi, Brier / ECE
- [x] Eşik analizi (nested), alt grup analizi, adil dış doğrulama
- [x] SHAP ile açıklanabilirlik
- [x] XGBoost
- [x] Çoklu sınıf (0-4) / ordinal modelleme
- [x] Demo, girdi doğrulaması, testler, CI
- [ ] Demo ekran görüntüsü ve `v1.0` etiketi

İlk planlama notları: [docs/PLAN.md](docs/PLAN.md). Sprint durumu: [docs/SPRINTS.md](docs/SPRINTS.md).

## Sınırlılıklar

Cleveland veri seti küçüktür (n=303), tek merkezdir ve güncel ya da çeşitli klinik popülasyonları temsil etmeyebilir; güven aralıkları geniştir. Dış merkez verileri eksik ve prevalansları çok farklıdır. Sonuçlar klinik etkinlik kanıtı değildir.

## Lisans

MIT, bkz. [LICENSE](LICENSE).
