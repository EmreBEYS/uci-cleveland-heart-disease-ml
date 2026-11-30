# Yöntemler ve Neden Kullanıldıkları

Bu belge her yöntemin **hangi soruya cevap verdiğini**, **neden alternatiflerine tercih edildiğini** ve **ne sonuç verdiğini** açıklar. Tüm rakamlar `results/` altındaki dosyalardan gelir ve `python run_all.py` ile yeniden üretilir.

> Eğitim/araştırma amaçlıdır, tıbbi cihaz değildir.

## 0. Temel tasarım kararları

| Karar | Neden |
|---|---|
| **İkili hedef** (`num > 0`) | Klinik soru "darlık var mı?" Sınıf 1–4 arasında sadece 139 hasta var, çok sınıflı hedefte sınıf 4'te 13 örnek kalıyor. Ordinal sonuçlar ayrıca raporlandı (bölüm 9). |
| **Tüm ön işleme `Pipeline` içinde** | İmputasyon, ölçekleme ve one-hot'u tüm veride yapıp sonra CV'ye girmek test fold'unun bilgisini eğitime sızdırır (veri sızıntısı). Pipeline her fold'da yeniden fit eder. |
| **`chol==0` / `trestbps==0` → NaN** | Switzerland ve VA'da 0 "ölçülmedi" demek. Bunu gerçek değer saymak ölçeklemeyi ve merkez karşılaştırmasını bozar. |
| **Medyan / en sık değer imputasyonu** | n=303'te eksik sadece `ca` (4) ve `thal` (2). Karmaşık imputasyon (MICE, KNN) bu kadar az eksikte fark yaratmaz, ama sızıntı riskini artırır. |
| **Sabit sürümler** (`requirements.txt`) | Sonuçların tekrar üretilebilirliği; sklearn 1.8+ `penalty` parametresini kullanımdan kaldırdı, `l1_ratio` kullanılıyor. |

## 1. Neden Logistic Regression ana model?

* **Veri küçük (n=303, 13 özellik).** Düşük varyanslı, güçlü regülarize doğrusal model bu rejimde en güvenlisi.
* **Nested CV ile tuning skoru anlamlı artırmadı** (`results/tuning.csv`): LogReg AUC 0.915, SVC 0.909, RF 0.909. Hiperparametre aramak bu veride gürültüye uymaktan öteye gitmiyor.
* **Karmaşık modeller anlamlı kazanç getirmiyor** (`results/model_comparison.csv`): LogReg–RF p=0.80, LogReg–XGBoost p=0.57, LogReg–SVC p=0.68, Holm düzeltmesiyle tüm p=1.0. Eşit performansta **daha yorumlanabilir ve daha iyi kalibre edilebilir** model seçilir (Occam).
* Katsayılar doğrudan klinik yorumlanabilir ve SHAP (doğrusal) kesin hesaplanır.

## 2. Neden nested CV?

Aynı fold'larda hem hiperparametre seçip hem skor raporlamak iyimser sonuç verir. **İç döngü** (3-kat) parametre seçer, **dış döngü** (5-kat × 3 tekrar) hiç görmediği veride skor verir. Tekrar sayısı, tek bir şanslı/şanssız bölünmenin etkisini azaltır.

## 3. Neden bootstrap güven aralığı + dummy baseline?

* n=303'te nokta tahmin tek başına yanıltıcı: LogReg AUC **0.918 [0.885, 0.947]**. Küçük farklar (örn. 0.918 vs 0.910) bu aralığın içinde.
* Dummy (prior) baseline AUC **0.495**: görev şansa karşı ölçülüyor, %54 çoğunluk sınıfı accuracy'si "iyi" görünmesin diye.

## 4. Neden Nadeau–Bengio düzeltmeli t-test?

Tekrarlı CV'de fold'ların eğitim kümeleri çakışır, skorlar bağımsız değildir; sıradan eşleştirilmiş t-testi **fazla anlamlı** sonuç üretir. Nadeau–Bengio varyansı `(1/k + n_test/n_train)` ile düzeltir. Çoklu karşılaştırmada (6 model çifti) **Holm** düzeltmesi uygulandı. Sonuç: hiçbir model çifti ayırt edilemiyor, yani "XGBoost/RF daha iyi" iddiası bu veride desteklenmiyor.

## 5. Neden bu metrikler?

| Metrik | Neden |
|---|---|
| ROC-AUC | Eşikten bağımsız ayırt etme gücü. |
| Average precision / PR eğrisi | Pozitif sınıf performansına odaklanır, prevalans değişince (merkezler arası) ROC'tan daha duyarlı. |
| Precision, recall, F1 | Eşik bazlı klinik okuma: kaç alarm gerçek, kaç hasta yakalandı. |
| Log loss, Brier, ECE | **Olasılığın kendisinin** kalitesi. Risk skoru olarak kullanılacaksa AUC yetmez. |
| Karar eğrisi (net fayda) | Hangi eşik aralığında modelin "herkesi/hiç kimseyi tedavi et" stratejisinden iyi olduğunu gösterir. |

Hepsi %95 bootstrap CI ile (`results/metrics_logreg.csv`): AUC 0.918, AP 0.914, recall 0.806 [0.73, 0.87], precision 0.882, ECE 0.072.

## 6. Eşik seçimi: neden nested?

Eşiği OOF tahminlerinde seçip aynı tahminlerde duyarlılık/özgüllük raporlamak **iyimserdir** (eşik veriye uydurulmuş olur). Burada eşik yalnızca her dış fold'un *eğitim* kısmındaki iç OOF tahminlerinden seçildi (`results/threshold_nested.csv`):

| Strateji | Ort. eşik | Duyarlılık | Özgüllük |
|---|---|---|---|
| Sabit 0.50 | 0.50 | 0.801 | 0.894 |
| Youden (nested) | 0.505 | 0.801 | 0.890 |
| Duyarlılık ≥ 0.90 hedefi (nested) | 0.314 | **0.892** | 0.695 |

* Youden, 0.50'den farklı bir şey bulamadı: dengeli kullanım için 0.50 yeterli.
* "Tarama" modunda hedef 0.90 iken **gerçekleşen 0.892**, yani iyimserlik küçük (OOF'ta 0.914 görünüyordu).
* İki mod neden var: tarama/triyajda kaçırılan hasta yanlış alarmdan pahalıdır; teyit modunda tersi.

## 7. Cinsiyet alt grup analizi

Kadınlarda hasta oranı %26 (erkeklerde %55), eğitimde 97 kadının yalnızca 25'i hasta. Sonuç (`results/threshold_by_sex.csv`):

| Strateji | Duyarlılık erkek | Duyarlılık kadın | Fark |
|---|---|---|---|
| Sabit 0.50 | 0.819 | 0.720 | 0.099 |
| Ortak tarama eşiği (0.31) | 0.909 | 0.816 | 0.093 |
| Cinsiyete özel tarama eşiği | 0.895 | 0.864 | **0.031** |

Cinsiyete özel eşik farkı kapatıyor (kadın eşiği 0.21, erkek 0.34), ama bedeli kadınlarda özgüllüğün 0.83 → 0.64'e düşmesi ve n küçük olduğu için (≈25 hasta kadın) tahminin gürültülü olması. Bu bir **adalet/performans takası**, otomatik "düzeltme" değil; karar klinik bağlama bırakıldı.

## 8. Özellik sadeleştirme ve mühendisliği

`results/feature_sets.csv` (5×5 CV, düzeltilmiş t-testi):

| Özellik seti | AUC | Baza fark | p |
|---|---|---|---|
| Tümü (baz) | 0.9147 | | |
| `chol, fbs, trestbps` çıkarıldı | 0.9155 | +0.0008 | 0.89 |
| Baz + `thalach/(220−yaş)` | 0.9143 | −0.0004 | 0.80 |
| Sade + `thalach_ratio` | 0.9144 | −0.0003 | 0.96 |

* Sadeleştirme **kayıpsız**: 3 özellik çıkınca performans aynı. Pratikte 3 ölçüm daha az; `chol` ve `trestbps` ayrıca dış merkezlerde güvenilmez ölçüldü. Demo hâlâ 13 özelliği kabul ediyor (model kartıyla uyumlu), ama sade model geçerli bir alternatif.
* `thalach_ratio`: yaşa göre beklenen maksimum kalp hızı oranı klinik olarak anlamlı, ancak LogReg zaten `age` ve `thalach`'ı birlikte kullanıyor; yeni bilgi eklemiyor (anlamlı kazanç yok).

## 9. Neden SHAP, ve neden permutation importance ile karşılaştırıldı?

* **SHAP** model-bağımsız çerçevede hem global hem *hasta bazlı* açıklama verir; doğrusal modelde `LinearExplainer`, ağaçlarda `TreeExplainer` kesin (tahmin değil) hesap yapar. One-hot sütunlar orijinal özelliğe toplanarak raporlandı (`cp_4.0` yerine `cp`).
* **Tek bir önem yöntemine güvenmemek için** SHAP sıralaması, held-out fold'larda hesaplanan **permutation importance** ile karşılaştırıldı (`results/importance_comparison.csv`). Spearman ρ: LogReg 0.98, XGBoost 0.95, RF 0.93: yöntemler büyük ölçüde hemfikir. Tek anlamlı uyuşmazlık RF'de `sex` (SHAP sırası 8, permutation sırası 4).
* En etkili özellikler her üç modelde aynı: **`ca`, `cp`, `thal`** (ardından `oldpeak`, `sex`). `age`, `fbs`, `chol`, `trestbps` neredeyse katkısız, yani sadeleştirme bulgusuyla tutarlı.
* Yerel açıklamalar (`figures/11_shap_waterfall.png`): bir kaçırılan hasta (FN, p=0.08) `cp=3`, `ca=0`, `thal=3` gibi "sağlıklı" işaretlerle model tarafından düşük riske itilmiş: modelin yapısal körlüğünü gösteren örnek.

## 10. Neden XGBoost, neden bu kadar küçük?

README planındaki eksik modeldi ve "boosting yardım eder mi" sorusuna ampirik cevap gerekiyordu. Aynı nested CV protokolüyle, küçük veride aşırı uyumu sınırlamak için derinlik 1–3 ve güçlü regülarizasyon ile tune edildi. Seçilen: derinlik 1 (karar kütüğü), 300 ağaç, lr 0.03 → nested AUC **0.897**, LogReg'in (0.915) altında. Etkileşimsiz toplamsal yapı en iyisi çıktı; bu LogReg'in neden yeterli olduğunu da destekliyor.

## 11. Kalibrasyon: sigmoid vs isotonic

Kalibratör ayrı (iç) veride öğrenilip dış testte değerlendirildi (`results/calibration_methods.csv`, 3×5 CV):

| Model | Ham ECE | Sigmoid ECE | Isotonic ECE | Log loss: ham / sigmoid / isotonic |
|---|---|---|---|---|
| LogReg | 0.059 | **0.040** | 0.042 | 0.382 / **0.375** / 0.450 |
| RandomForest | 0.069 | 0.047 | **0.036** | 0.400 / **0.382** / 0.448 |
| XGBoost | 0.039 | 0.036 | 0.041 | 0.390 / 0.391 / 0.499 |

**Isotonic en çok n=303'te zarar verir:** ECE'yi bazen iyileştirse de log loss'u belirgin kötüleştirir (basamaklı, aşırı uyumlu çıktı, 0/1'e yakın olasılıklar). Küçük veride **sigmoid (Platt)** daha güvenli; LogReg zaten kalibre olduğundan kazanç küçük. Bu yüzden son modelde ek kalibrasyon yok.

## 12. Dış doğrulama: neden "adil" karşılaştırma ve LOSO?

İlk analiz Cleveland'da eğitilen modeli, diğer merkezlerde %65–99 eksik olan `ca/thal/slope` sütunlarını impute ederek test ediyordu: bu **modelin değil, eksik verinin** cezası. Düzeltmeler (`results/external_validation.csv`, `results/loso.csv`):

1. Yalnızca dört merkezde de bulunan **10 ortak özellikle** model eğitildi.
2. **Merkez-içi CV** referansı eklendi: o merkez kendi verisinde ne kadar ayırt edilebilir?
3. **Leave-one-site-out**: kalan 3 merkezle eğit, dördüncüsünde test et.
4. Kalibrasyon: ortalama tahmin−gözlenen fark, kalibrasyon eğimi, kesişim düzeltmesiyle Brier iyileşmesi.

| Test merkezi | Prevalans | Cleveland→merkez (10 ortak) | Merkez-içi CV | LOSO |
|---|---|---|---|---|
| Hungarian | 0.36 | 0.881 | 0.898 | 0.887 |
| VA | 0.74 | 0.743 | 0.691 | 0.750 |
| Switzerland | 0.93 | 0.750 | 0.637 | 0.734 |

**Yorumlar**

* **Hungarian:** model taşınıyor (0.88 ≈ merkez-içi 0.90). Düşüş yok.
* **VA ve Switzerland:** AUC düşüşünün büyük kısmı *transfer başarısızlığı değil*: o merkezlerin kendi içinde bile AUC 0.69 ve 0.64. Cleveland-eğitimli model merkez-içi modelden daha iyi. Sebepler: çok yüksek hasta oranı (Switzerland %93, yalnız 8 sağlıklı → AUC CI [0.59, 0.90]), VA'da %26–28 eksik ölçüm ve neredeyse tamamen erkek popülasyon.
* **Kalibrasyon bozuluyor:** Switzerland'de ortalama tahmin gözlenenden 0.29–0.31 düşük (prevalans kayması); kesişimi merkeze göre düzeltmek Brier'i 0.186 → 0.055'e indiriyor. Yani *AUC taşınıyor ama olasılıklar taşınmıyor*: model başka merkezde kullanılacaksa yeniden kalibre edilmeli.
* Sonuç: "model başka popülasyonlara taşınmıyor" ifadesi Hungarian için yanlış, VA/Switzerland için ise veri kalitesi ve prevalans kaymasıyla karışıyor. Daha doğru ifade: **sıralama gücü (AUC) kısmen korunur, olasılık kalibrasyonu korunmaz.**

## 13. Ordinal hedef (0–4)

`results/ordinal.csv`, `results/ordinal_vs_binary.csv`. Yöntemler: çok sınıflı (multinomial) LogReg, Frank–Hall kümülatif ikili LogReg (P(y>k)), statsmodels `OrderedModel` (ordinal logit).

| Model | Accuracy | QWK | MAE | Binary AUC (P(y>0)) |
|---|---|---|---|---|
| Multinomial LogReg | 0.590 | 0.593 | 0.601 | 0.912 |
| Frank–Hall | 0.593 | 0.612 | 0.587 | 0.913 |
| OrderedLogit | 0.600 | **0.680** | **0.556** | 0.912 |

* **QWK** sınıf sıralamasını bilir: 4'ü 0 sanmak 4'ü 3 sanmaktan çok daha kötü cezalanır, düz accuracy bunu görmez. Ordinal modeller (özellikle OrderedLogit) multinomialdan QWK'da açık farkla iyi, çünkü sıralı yapıyı parametre tasarrufuyla kullanıyorlar.
* Hata matrisinde sağlıklı (0) hastalar iyi ayrılıyor (≈157/164) ama 1–4 arası şiddet derecelendirmesi zayıf; sınıf 4'te (n=13) hiçbir model doğru tahmin yapamıyor. Şiddet tahmini bu özelliklerle güvenilir değil.
* **Ordinal bilgi binary performansı artırmıyor:** AUC farkı +0.0001 (multinomial, p=0.95), 0.000 (Frank–Hall; ilk kümülatif model zaten aynı ikili model), −0.006 (OrderedLogit, p=0.47). Ek şiddet etiketi bu veri boyutunda ek sinyal getirmiyor.

## 14. Sınırlılıklar (dürüstçe)

* n=303 ve tek merkez; CI'lar geniş, birçok karşılaştırma "ayırt edilemiyor" ile bitiyor, bu bir bulgu, başarısızlık değil.
* Cinsiyete özel eşik tahminleri ≈25 hasta kadına dayanıyor.
* Dış merkez verileri eski ve eksik; etiket tanımı merkezler arasında tam eşit olmayabilir.
* Hiçbir sonuç klinik fayda kanıtı değildir.
