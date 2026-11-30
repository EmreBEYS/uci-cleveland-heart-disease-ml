# Sprint Planı

Her sprint yaklaşık 1 hafta (hafif tempo: günde 1–2 saat). Sıralama bağımlılıklara göre: önce altyapı, çünkü sonraki sprintlerin hepsi ortak kod ve `results/` çıktılarına dayanıyor.

| Sprint | Tema | Kapattığı eksikler |
|---|---|---|
| 0 | Altyapı ve temizlik | kod tekrarı, sonuçların dosyaya yazılmaması, sabitlenmemiş bağımlılıklar, `penalty` uyarısı |
| 1 | Doğru ölçüm ve eşik | eksik metrikler, iyimser eşik seçimi, kadınlarda düşük duyarlılık |
| 2 | Açıklanabilirlik ve ek modeller | SHAP, XGBoost, isotonic kalibrasyon |
| 3 | Dış doğrulama ve ordinal hedef | adil dış doğrulama, 0–4 sınıf analizi |
| 4 | Ürün ve teslim | demo arayüzü, girdi doğrulaması, testler, CI, analiz belgesi |

---

## Sprint 0: Altyapı ve temizlik

**Hedef:** Tek komutla tüm sonuçları yeniden üreten, tekrarsız bir kod tabanı.

- [x] `data/raw/` içindeki kullanılmayan UCI dosyalarını sil ya da `.gitignore`'a ekle (`new.data`, `cleve.mod`, `costs/` vb.)
- [x] `src/` yapısı: `preprocessing.py` (ortak pipeline), `data.py` (yükleme, `chol==0 -> NaN`), `evaluation.py` (OOF, bootstrap CI, ECE)
- [x] Script'leri bu modülleri kullanacak şekilde sadeleştir
- [x] Tüm sayısal çıktıları `results/*.csv|json` olarak yaz (baseline, tuning, advanced)
- [x] `requirements.txt`'i sabit sürümlere çek, `python-version` belirt
- [x] `LogisticRegression(penalty=...)` yerine `l1_ratio` kullan (sklearn 1.8+ uyarısı)
- [x] Minimum testler: veri yükleme (303 satır, 14 kolon), pipeline fit/predict, kayıtlı model yüklenebiliyor

**Bitti sayılır:** `python run_all.py` temiz klonda hatasız çalışır, `results/` dolar, `pytest` geçer, uyarı yok.

---

## Sprint 1: Doğru ölçüm ve eşik

**Hedef:** Raporlanan rakamların iyimser olmadığından ve klinik açıdan anlamlı olduğundan emin olmak.

- [x] Eksik metrikler: precision, recall, F1, log loss, PR eğrisi, average precision (hepsi CI ile)
- [x] Eşiği nested CV ile seç: iç döngüde eşik, dış döngüde duyarlılık/özgüllük raporla
- [x] Cinsiyet bazlı analiz: ortak eşik vs cinsiyete özel eşik, kadınlarda duyarlılık farkı kapanıyor mu
- [x] Özellik sadeleştirme (`chol`, `fbs`, `trestbps` çıkar) sonucunu tek tabloda net raporla
- [x] Basit özellik mühendisliği denemesi (örn. `thalach` yaş beklentisine oranı), CV'de anlamlı kazanç var mı

**Bitti sayılır:** Eşik tablosu nested sonuçlara dayanıyor, `model_card.json` yeni eşiklerle güncellenmiş, kadın/erkek duyarlılık farkı sayısal olarak yorumlanmış.

---

## Sprint 2: Açıklanabilirlik ve ek modeller

**Hedef:** README'deki planı kapatmak.

- [x] SHAP: LogReg için linear explainer, RF/XGBoost için tree explainer
- [x] Global grafikler (summary/bar), 3–4 hasta için yerel açıklama (waterfall)
- [x] SHAP sıralamasını permutation importance ile karşılaştır, uyuşmazlıkları yorumla
- [x] XGBoost'u aynı nested CV protokolüyle ekle
- [x] Kalibrasyon: sigmoid vs isotonic, ayrı veri üzerinde değerlendir
- [x] Model karşılaştırmasını yeniden yap (düzeltilmiş t-testi, tüm model çiftleri)

**Bitti sayılır:** `figures/` altında SHAP grafikleri, model tablosunda XGBoost ve isotonic satırları, README yol haritası güncel.

---

## Sprint 3: Dış doğrulama ve ordinal hedef

**Hedef:** Projenin en ilginç bulgusunu (başka merkezlerde AUC düşüşü) sağlamlaştırmak.

- [x] Sadece 4 merkezde ortak bulunan özelliklerle ayrı model eğit (Cleveland'da eğit, diğerlerinde test et)
- [x] Leave-one-site-out: her merkez sırayla test, kalanlar eğitim
- [x] Merkez farkını incele: hasta oranı kayması, eksik veri örüntüsü, kalibrasyonun merkezlere göre bozulması
- [x] Ordinal/çoklu sınıf (0–4): multinomial LogReg ve ordinal regresyon, hata matrisi ve QWK
- [x] Binary vs ordinal: ordinal bilgi binary performansı artırıyor mu

**Bitti sayılır:** Dış doğrulama tablosu adil karşılaştırmayla yeniden üretilmiş, AUC düşüşünün olası nedenleri belgelenmiş, ordinal sonuçlar `results/` altında.

---

## Sprint 4: Ürün ve teslim

**Hedef:** Projeyi dışarıdan biri açıp anlayıp deneyebilsin.

- [x] Streamlit (veya Gradio) demo: hasta bilgisi gir, olasılık + iki eşikte karar + SHAP açıklaması göster
- [x] Girdi doğrulaması: geçersiz kodlar (örn. `cp=9`) için hata, aralık dışı değerler için uyarı (pydantic ya da basit şema)
- [x] Testleri genişlet: doğrulama, eşik mantığı, model kartı tutarlılığı
- [x] GitHub Actions: `pytest` + lint (ruff) her push'ta (workflow yazıldı, GitHub'da henüz çalıştırılmadı)
- [x] `notebooks/analysis.ipynb`: bulguları baştan sona anlatan okunabilir analiz
- [x] README'yi son sonuçlarla güncelle
- [ ] Demo ekran görüntüsü (headless tarayıcı Streamlit'i render edemedi; elle eklenmeli)
- [ ] Sürüm etiketi (`v1.0`): commit/push sonrası `git tag v1.0` ile atılacak

**Bitti sayılır:** Temiz klondan `pip install` + `streamlit run app.py` çalışıyor, CI yeşil, README son sonuçları yansıtıyor.

---

## Riskler

- **Veri küçük (n=303):** Sprint 1–2'deki küçük farklar gürültü sınırında olabilir. Her karşılaştırmada CI ve anlamlılık testi raporlanacak, "daha iyi" demek için kanıt aranacak.
- **Dış doğrulama merkezleri çok eksik veri içeriyor:** Sprint 3'te beklenen sonuç "model taşınmıyor" olabilir. Bu da geçerli ve değerli bir bulgu.
- **Tıbbi iddia riski:** Tüm çıktılarda ve demoda "tıbbi cihaz değildir" uyarısı kalacak.


---

## Durum

Sprint 0–4 tamamlandı (açık kalan 2 madde yukarıda işaretli). Yöntem gerekçeleri ve sayısal sonuçlar: [METHODS.md](METHODS.md).
