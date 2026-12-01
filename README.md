# ✈️ Sensör Verileriyle Kestirimci Bakım (Predictive Maintenance) ve Kalan Faydalı Ömür (RUL) Tahmin Sistemi

**NASA C-MAPSS (Turbofan Motor Bozulma Simülasyonu)** çok değişkenli zaman serisi verileri üzerinde **nedensel (sızıntısız) özellik mühendisliği**, **6 farklı ML/DL model kıyaslaması (Scikit-learn, LightGBM, XGBoost, PyTorch GPU)**, **SHAP tabanlı Açıklanabilir Yapay Zeka (XAI)** ve **Streamlit + FastAPI canlı izleme kokpitini** birleştiren uçtan uca portfolyo projesi.

---

## 🎯 Problem Tanımı ve Mühendislik Yaklaşımı

Endüstriyel kestirimci bakımda amaç yalnızca "arıza var/yok" sınıflandırması yapmak değil, motorun sensörlerinden (sıcaklık, basınç, devir, soğutma akışı) gelen geçmiş zaman serisini analiz ederek **arızalanmasına kaç çalışma döngüsü kaldığını (Remaining Useful Life — RUL)** tahmin etmek ve bu kararın **fiziksel kök nedenini** bakım mühendisine açıklayabilmektir.

### Kritik Mühendislik Prensipleri
- **Sıfır Veri Sızıntısı (Zero Data Leakage):** Eğitim/doğrulama ayrımı rastgele satırlarla değil, motor kimliği bazında **5-Katlı `GroupKFold` (`unit_id`)** ile yapılır. Tüm ölçekleyiciler (`StandardScaler`) yalnızca ilgili katmanın eğitim motorları üzerinde fit edilir ve tüm rolling/EMA/eğim/baseline özellikleri **tamamen nedensel (yalnızca geçmişe bakan)** biçimde hesaplanır.
- **Parçalı Doğrusal (Piecewise Linear) Hedef:** Motorun sağlıklı erken döneminde ölçülebilir aşınma olmadığından eğitim RUL değerleri üstten **125 döngü** ile sınırlandırılır; test değerlendirmesi ise resmi NASA benchmark protokolüne uygun olarak **kırpılmamış `RUL_FD001.txt`** üzerinde yapılır.
- **NASA PHM08 Asimetrik Ceza Skoru:** Kestirimci bakımda **geç tahmin** ($\hat{y} > y$) arızayı kaçırma riski taşıdığı için **erken tahminden** ($\hat{y} < y$) üstel olarak daha ağır cezalandırılır:
  $$S = \sum_{i=1}^{N} \begin{cases} e^{-d_i / 13} - 1, & d_i < 0 \\ e^{d_i / 10} - 1, & d_i \ge 0 \end{cases}, \quad d_i = \hat{y}_i - y_i$$

---

## 📊 Model Kıyaslama Sonuçları (NASA C-MAPSS FD001 — 100 Test Motoru)

| Sıra | Model | Kategori | 5-Fold CV RMSE | Test RMSE ↓ | Test MAE ↓ | Test R² ↑ | NASA Asimetrik Skor ↓ | Geç Tahmin (%) | Eğitim Süresi |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **XGBoost (Gradient Boosting)** | Tabular Ana Model | 9.73 | **12.26** | 9.24 | **0.9130** | **192.3** | 49.0% | 60.1 sn |
| 2 | **LightGBM (Gradient Boosting)** | Tabular Ana Model | 9.60 | **12.32** | 9.15 | 0.9121 | 195.0 | 49.0% | 18.2 sn |
| 3 | **Attention Bi-LSTM (PyTorch GPU)** | Derin Öğrenme | **8.86** | 12.60 | **9.14** | 0.9081 | 257.7 | 51.0% | 30.8 sn |
| 4 | Random Forest | Baseline | 10.86 | 12.76 | 9.51 | 0.9058 | 210.4 | 53.0% | 79.0 sn |
| 5 | 1D-CNN (Temporal ConvNet, GPU) | Derin Öğrenme | 13.32 | 15.90 | 12.76 | 0.8536 | 291.8 | 21.0% | 25.9 sn |
| 6 | Ridge Regression | Baseline | 15.67 | 17.30 | 14.04 | 0.8266 | 456.7 | 55.0% | 0.6 sn |

![Model Kıyaslama](reports/figures/05_model_comparison_metrics.png)

### Öne Çıkan Mühendislik Bulguları
- **Özellik Mühendisliğinin Gücü:** 21 sensörden 10 sabit/gürültülü sütun (`op_setting_1–3`, `s1, s5, s6, s10, s16, s18, s19`) elendikten sonra 14 bilgi taşıyıcı sensörden üretilen **188 nedensel zaman serisi özelliği** (rolling mean/std, EMA-5/20, momentum farkı, vektörleştirilmiş OLS eğimleri, sağlıklı başlangıç baseline sapması ve 5 havacılık fizik oranı) sayesinde **XGBoost (RMSE 12.26, NASA 192.3)** ve **LightGBM (RMSE 12.32, NASA 195.0)** endüstri/literatür benchmark seviyesine ulaştı.
- **Derin Öğrenme (RTX 3060 CUDA):** `seq_len = 30` kayar pencere üzerinde eğitilen **Attention Bi-LSTM**, en düşük 5-Fold CV RMSE (**8.86**) ve en düşük Test MAE (**9.14**) değerini yalnızca 30.8 saniyede elde etti.

![Motor RUL Yörüngeleri](reports/figures/08_engine_rul_trajectories.png)

---

## 🔍 Açıklanabilir Yapay Zeka (SHAP) ve Türkçe Kök Neden Tanısı

Lider ağaç tabanlı model (**XGBoost**) üzerinde 5 katman ortalamalı kesin **TreeSHAP** hesaplanır ve aynı sensörden türetilen tüm istatistiksel özelliklerin katkıları toplamsallık özelliğiyle fiziksel sensör bazında birleştirilir.

### Örnek Kritik Motor Çıktısı — Test Motoru #34 (Döngü 203 | Gerçek RUL: 7, Tahmin: 5.2)
- **Sensör 11 (`Ps30` — HPC Çıkış Statik Basıncı)** değerindeki **yükseliş**, kalan faydalı ömrü yaklaşık **-23.0 döngü** azalttı (toplam ömür düşüşünün **%26.7**'i).
- **Sensör 4 (`T50` — LPT Çıkış Toplam Sıcaklığı)** değerindeki **yükseliş**, kalan faydalı ömrü yaklaşık **-13.2 döngü** azalttı (toplam ömür düşüşünün **%15.3**'i).
- **Sensör 15 (`BPR` — Bypass Oranı)** değerindeki **yükseliş**, kalan faydalı ömrü yaklaşık **-8.4 döngü** azalttı (toplam ömür düşüşünün **%9.8**'i).

![Global SHAP Sensör Önemi](reports/figures/10_shap_sensor_importance.png)

![Kritik Motor Lokal SHAP](reports/figures/11_shap_critical_engine_waterfall.png)

---

## 🗂️ Proje Mimarisi

```text
predictive-maintenance-rul/
├── run_pipeline.py            # Uçtan uca tüm eğitim ve analiz boru hattını tek komutla çalıştırır
├── requirements.txt           # Python bağımlılıkları
├── pyproject.toml             # Proje ve pytest yapılandırması
├── data/
│   ├── raw/                   # NASA C-MAPSS ham dosyaları
│   └── processed/             # 188 nedensel özellikli Parquet veri setleri
├── models/                    # Kaydedilmiş 5-Fold ensemble modeller (.joblib & .pt) ve metrikler
├── reports/
│   └── figures/               # EDA, model kıyaslama, hata analizi ve SHAP görselleri (11 grafik)
├── src/
│   ├── config.py              # Sabitler, yollar ve 21 sensörün fiziksel havacılık sözlüğü
│   ├── data_loader.py         # Otomatik indirme, RUL oluşturma ve CSV/TXT dosya ayrıştırıcı
│   ├── eda.py                 # Sabit/gürültülü sensör eleme ve EDA görselleştirmeleri
│   ├── features.py            # Sızıntısız zaman serisi özellik mühendisliği (rolling, EMA, slope, oran)
│   ├── metrics.py             # RMSE, MAE, R², NASA PHM08 Asimetrik Skor ve risk sınıfları
│   ├── modeling_utils.py      # FoldEnsemble sarmalayıcı sınıfı
│   ├── train_tabular.py       # 5-Fold GroupKFold: Ridge, Random Forest, LightGBM, XGBoost
│   ├── deep_models.py         # PyTorch 1D-CNN ve Attention Bi-LSTM mimarileri
│   ├── train_deep.py          # PyTorch GPU kayar pencere eğitimi
│   ├── evaluate.py            # 6 modelin tek tabloda kıyaslanması ve hata analizi
│   ├── explainability.py      # TreeSHAP global/lokal analiz ve Türkçe tanı motoru
│   └── inference.py           # Birleşik tekil motor çıkarım servisi (RUL + Risk + SHAP)
├── api/
│   └── main.py                # FastAPI REST API (/health, /models, /predict, /predict/file)
├── app/
│   └── streamlit_app.py       # 3 sekmeli etkileşimli Streamlit Kestirimci Bakım Kokpiti
└── tests/
    └── test_pipeline.py       # Asimetrik skor, sıfır sızıntı (nedensellik), çıkarım ve API testleri
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Ortam Kurulumu
```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Tüm Boru Hattını Yeniden Çalıştırma (Opsiyonel — Eğitilmiş Modeller Hazırdır)
```powershell
python run_pipeline.py --subset FD001
```

### 3. Canlı Streamlit Kokpitini Başlatma
```powershell
streamlit run app/streamlit_app.py
```
- **Sekme 1 (Canlı Motor İzleme):** 100 NASA test motorundan seçim veya kendi CSV/TXT sensör dosyanızı yükleme, zaman yolculuğu döngü kaydırıcısı, RUL göstergesi (Gauge), risk alarmı (`KRİTİK < 30`, `UYARI 30–60`, `NORMAL > 60`) ve sensör bozulma trendleri.
- **Sekme 2 (SHAP Kök Neden):** Seçili motor ve döngü için sensör bazlı SHAP etki şelalesi ve Türkçe mühendislik tanı kartları.
- **Sekme 3 (Model Kıyaslama & EDA):** 6 modelin benchmark tablosu ve 11 analiz grafiği.

### 4. FastAPI REST Servisini Başlatma
```powershell
uvicorn api.main:app --reload
```
- Swagger / OpenAPI dokümantasyonu: `http://127.0.0.1:8000/docs`
- Uç noktalar: `GET /health`, `GET /models`, `POST /predict`, `POST /predict/file`

### 5. Otomatik Testleri Çalıştırma
```powershell
pytest
```
