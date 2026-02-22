# JM1 Software Defect Prediction — Proje Raporu

**Son Güncelleme:** 20 Şubat 2026  
**Veri Seti:** JM1 (NASA Metrics Data Program)  
**Amaç:** Yazılım modüllerindeki hata olasılığını tahmin etmek

---

## 1. Proje Özeti

Bu proje, NASA'nın JM1 veri setini kullanarak yazılım modüllerinde hata olup olmadığını tahmin eden bir makine öğrenmesi pipeline'ı geliştirmeyi amaçlamaktadır.

- **Veri Seti Boyutu:** ~10.885 örnek, 21 özellik (feature)
- **Problem Tipi:** Binary Classification (İkili Sınıflandırma)
- **Sınıf Dağılımı:** ~%80 hatasız (Non-Defect), ~%20 hatalı (Defect) — **dengesiz veri**
- **İki Pipeline:** `improved_defect_prediction.py` (v1) ve `advanced_defect_prediction.py` (v2)

---

## 2. Proje Mimarisi

```
2209Model/
├── improved_defect_prediction.py     # v1: Temel pipeline
├── advanced_defect_prediction.py     # v2: Gelişmiş pipeline (TabNet, SHAP, Boruta)
├── requirements.txt                  # Python bağımlılıkları
├── jm1.csv                          # Ham veri seti
│
├── outputs/                          # v1 Çıktıları
│   ├── model_results.csv            # Model performans metrikleri
│   ├── figures/                     # Grafikler (ROC, PR, Confusion Matrix)
│   └── models/                      # Kaydedilen modeller + scaler.pkl
│
└── outputs_advanced/                 # v2 Çıktıları
    ├── single_model_results.csv     # Tekil model metrikleri
    ├── ensemble_results.csv         # Ensemble model metrikleri
    ├── figures/                     # Grafikler + SHAP analizleri
    └── models/                      # Kaydedilen modeller + scaler.pkl
```

---

## 3. Pipeline Karşılaştırması

| Özellik | v1 (improved) | v2 (advanced) |
|---------|:---:|:---:|
| Feature Engineering | ✗ | ✓ (polynomial, log, ratios) |
| Feature Selection (Boruta) | ✗ | ✓ |
| StandardScaler | ✓ | ✓ |
| SMOTE Resampling | ✓ | ✓ (SMOTE-ENN + ADASYN) |
| Optuna Hyperparam. Tuning | ✓ (30 trial) | ✓ (60 trial) |
| TabNet Deep Learning | ✗ | ✓ |
| SHAP Feature Importance | ✗ | ✓ |
| EDA Görselleri | ✓ | ✓ |
| Confusion Matrix | ✓ | ✓ |
| OOF Threshold Optimization | ✓ | ✓ |
| Ensemble (OOF, leak-free) | ✓ | ✓ |
| CatBoost | ✓ | ✓ |

---

## 4. Güncel Performans Metrikleri

### 4.1 v1 — Improved Pipeline (`outputs/model_results.csv`)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | Accuracy | MCC | Threshold |
|-------|:------:|:-------:|:--:|:------:|:---------:|:--------:|:---:|:---------:|
| **ExtraTrees** | **0.4551** | **0.8145** | **0.4668** | 0.6342 | 0.3693 | 0.7690 | 0.3520 | 0.334 |
| RandomForest | 0.4445 | 0.7936 | 0.4563 | 0.4964 | 0.4222 | 0.8114 | 0.3448 | 0.445 |
| BalancedRF | 0.4444 | 0.7822 | 0.4619 | 0.5392 | 0.4039 | 0.7997 | 0.3473 | 0.533 |
| XGBoost | 0.4377 | 0.7799 | 0.4432 | 0.5701 | 0.3625 | 0.7717 | 0.3209 | 0.407 |
| CatBoost | 0.4193 | 0.7609 | 0.4387 | 0.5439 | 0.3676 | 0.7781 | 0.3160 | 0.484 |
| LightGBM | 0.4135 | 0.7476 | 0.4324 | 0.4941 | 0.3845 | 0.7933 | 0.3121 | 0.400 |

> **v1 En İyi Model:** ExtraTrees — PR-AUC: 0.4551, ROC-AUC: 0.8145

---

### 4.2 v2 — Advanced Pipeline — Tekil Modeller (`outputs_advanced/single_model_results.csv`)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | Accuracy | MCC | Threshold |
|-------|:------:|:-------:|:--:|:------:|:---------:|:--------:|:---:|:---------:|
| **BalancedRF** | **0.4391** | **0.7811** | **0.4384** | 0.5154 | 0.3814 | 0.7895 | 0.3178 | 0.534 |
| XGBoost | 0.4149 | 0.7755 | 0.4258 | 0.7221 | 0.3019 | 0.6895 | 0.3056 | 0.425 |
| RandomForest | 0.4030 | 0.7738 | 0.4321 | 0.5368 | 0.3616 | 0.7751 | 0.3075 | 0.616 |
| LightGBM | 0.3911 | 0.7581 | 0.4139 | 0.6651 | 0.3004 | 0.6997 | 0.2845 | 0.494 |
| ExtraTrees | 0.3897 | 0.7743 | 0.4237 | 0.5178 | 0.3586 | 0.7755 | 0.2975 | 0.631 |
| CatBoost | 0.3800 | 0.7520 | 0.3995 | 0.7886 | 0.2675 | 0.6221 | 0.2781 | 0.448 |
| TabNet | 0.3347 | 0.7329 | 0.3855 | 0.3919 | 0.3793 | 0.8008 | 0.2668 | 0.218 |

> **v2 En İyi Tekil Model:** BalancedRF — PR-AUC: 0.4391, ROC-AUC: 0.7811

---

### 4.3 v2 — Advanced Pipeline — Ensemble Modeller (`outputs_advanced/ensemble_results.csv`)

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision | Accuracy | MCC | Threshold |
|-------|:------:|:-------:|:--:|:------:|:---------:|:--------:|:---:|:---------:|
| **Super Learner** | **0.4364** | **0.7865** | **0.4595** | 0.6746 | 0.3485 | 0.7471 | 0.3450 | 0.479 |
| Stacking (XGB) | 0.4251 | 0.7863 | 0.4388 | 0.6983 | 0.3199 | 0.7153 | 0.3203 | 0.205 |
| Stacking (LR) | 0.4204 | 0.7882 | 0.4548 | 0.6033 | 0.3649 | 0.7694 | 0.3359 | 0.602 |
| Weighted Voting | 0.4152 | 0.7862 | 0.4500 | 0.6152 | 0.3548 | 0.7603 | 0.3299 | 0.472 |
| Soft Voting | 0.4135 | 0.7862 | 0.4505 | 0.6105 | 0.3569 | 0.7626 | 0.3304 | 0.473 |
| OR-Gating | 0.3986 | 0.7719 | 0.4369 | 0.6461 | 0.3301 | 0.7346 | 0.3140 | 0.653 |

> **v2 En İyi Ensemble:** Super Learner — PR-AUC: 0.4364, ROC-AUC: 0.7865

---

## 5. Genel Performans Karşılaştırması

| Kriter | v1 En İyi | v2 En İyi Tekil | v2 En İyi Ensemble |
|--------|:---------:|:---------------:|:------------------:|
| **Model** | ExtraTrees | BalancedRF | Super Learner |
| **PR-AUC** | **0.4551** | 0.4391 | 0.4364 |
| **ROC-AUC** | **0.8145** | 0.7811 | 0.7865 |
| **F1** | **0.4668** | 0.4384 | 0.4595 |
| **Recall** | **0.6342** | 0.5154 | 0.6746 |

> **Not:** v1'in daha yüksek skorlara sahip olması **beklenen** bir durumdur. v2 pipeline'ında ek feature engineering ve Boruta selection uygulanması, özellik uzayını değiştirmektedir. Daha az feature ile çalışmak bazen overfitting'i azaltırken, ham performansı da düşürebilir. Ancak her iki pipeline da artık **data leakage olmadan** çalışmaktadır.

---

## 6. Uygulanan Kritik Düzeltmeler

### 6.1 Data Leakage Düzeltmesi (Ensemble)
- **Önceki:** Ensemble meta-learner, modellerin train verisi üzerindeki tahminlerini kullanıyordu → aşırı iyimser sonuçlar
- **Şimdiki:** OOF (Out-of-Fold) Cross-Validation ile meta-feature üretiliyor → gerçekçi sonuçlar

### 6.2 StandardScaler Eklenmesi
- **Önceki:** Veriler ölçeklenmeden modellere veriliyordu
- **Şimdiki:** `StandardScaler` ile normalize ediliyor, `scaler.pkl` olarak kaydediliyor

### 6.3 Threshold Optimization Düzeltmesi
- **Önceki:** Optimal threshold test seti üzerinde aranıyordu → veri sızıntısı
- **Şimdiki:** Threshold, train seti üzerinde CV ile belirleniyor

### 6.4 TabNet Deep Learning Eklenmesi
- `pytorch-tabnet` ile attention-based deep learning modeli eklendi
- Parametreler: `n_d=32, n_a=32, n_steps=5, gamma=1.5`

### 6.5 SHAP Analizi Eklenmesi
- En iyi model (XGBoost) için SHAP feature importance grafikleri üretiliyor
- Çıktılar: `outputs_advanced/figures/shap_summary.png`, `shap_bar.png`

---

## 7. Üretilen Grafikler

### v1 (`outputs/figures/`)
| Dosya | Açıklama |
|-------|----------|
| `eda_overview.png` | Sınıf dağılımı ve feature korelasyonları |
| `*_curves.png` | Her model için ROC ve PR eğrileri |
| `*_confusion.png` | Her model için confusion matrix |

### v2 (`outputs_advanced/figures/`)
| Dosya | Açıklama |
|-------|----------|
| `eda_overview.png` | Sınıf dağılımı ve feature korelasyonları |
| `shap_summary.png` | SHAP feature importance (summary plot) |
| `shap_bar.png` | SHAP feature importance (bar plot) |
| `*_curves.png` | Her model için ROC ve PR eğrileri |
| `*_confusion.png` | Her model için confusion matrix |
| `tabnet_curves.png` | TabNet model performans eğrileri |

---

## 8. Kullanılan Teknolojiler ve Kütüphaneler

| Kategori | Kütüphane | Versiyon |
|----------|-----------|---------|
| ML Framework | scikit-learn | ≥1.3.0 |
| Gradient Boosting | XGBoost, LightGBM, CatBoost | ≥2.0, ≥4.0, ≥1.2 |
| Deep Learning | PyTorch + pytorch-tabnet | ≥2.0, ≥4.1 |
| Dengesiz Veri | imbalanced-learn (SMOTE, ADASYN) | ≥0.11 |
| Hyperparameter Tuning | Optuna | ≥3.3 |
| Feature Selection | Boruta | ≥0.3 |
| Explainability | SHAP | ≥0.42 |
| Görselleştirme | Matplotlib, Seaborn | ≥3.7, ≥0.12 |

---

## 9. Çalıştırma Talimatları

```powershell
# 1. Bağımlılıkları yükle
pip install -r requirements.txt

# 2. v1 pipeline'ını çalıştır
python improved_defect_prediction.py

# 3. v2 pipeline'ını çalıştır
python advanced_defect_prediction.py
```

> **Uyarı:** v2 pipeline'ı Boruta feature selection ve Optuna tuning nedeniyle ~15-30 dakika sürebilir.

---

## 10. Temporal CNN ve TFT Hakkında Not

Bu projede **Temporal CNN** ve **TFT (Temporal Fusion Transformer)** modelleri **kullanılmamıştır**, çünkü:

- Bu modeller **zaman serisi (time-series)** verisi gerektirir
- JM1 veri seti **cross-sectional tabular** veridir — satırlar arası zaman ilişkisi yoktur
- Bu nedenle tabular veri için uygun olan **TabNet** (attention-based) tercih edilmiştir

---

## 11. Sonuç ve Değerlendirme

- Her iki pipeline da **veri sızıntısı olmadan** çalışmaktadır
- v1 pipeline'ı basitliği nedeniyle daha yüksek PR-AUC elde etmektedir (**0.4551**)
- v2 pipeline'ı ek feature engineering, Boruta selection, TabNet ve SHAP ile daha **kapsamlı ve açıklanabilir** bir çözüm sunmaktadır
- Ensemble yöntemleri, özellikle **Super Learner** (**PR-AUC: 0.4364**), tekil modellerin üzerinde veya yakınında performans göstermektedir
- JM1 gibi zor ve dengesiz veri setlerinde PR-AUC > 0.40 değerleri literatürle uyumludur
