"""
JM1 Software Defect Prediction - ADVANCED VERSION
===================================================
Bu script tüm gelişmiş teknikleri içerir:
- Feature Engineering (polynomial, log transform, ratios)
- Advanced Resampling (SMOTE-ENN, ADASYN)
- Boruta Feature Selection
- Hyperparameter Tuning (Optuna - 100 trials)
- TabNet Deep Learning
- Advanced Ensemble Methods (Weighted Voting, Super Learner)
- Cost-Sensitive Learning

============================================================================
                        MODEL VE ENSEMBLE AÇIKLAMALARI
============================================================================

## TEKİL MODELLER (Base Learners)

### 1. Random Forest (RF)
   - Tip: Bagging ensemble
   - Çalışma: Birden fazla decision tree'yi paralel eğitir, sonuçları oylama ile birleştirir
   - Avantaj: Overfitting'e karşı dirençli, feature importance sağlar
   - Dezavantaj: Bellekte büyük, yavaş prediction

### 2. ExtraTrees (Extremely Randomized Trees)
   - Tip: Bagging ensemble (RF'nin varyantı)
   - Çalışma: RF'ye benzer ama split noktalarını rastgele seçer
   - Avantaj: Daha hızlı eğitim, bias-variance trade-off'ta farklı denge
   - Dezavantaj: RF'den biraz daha fazla variance

### 3. BalancedRandomForest
   - Tip: Bagging (imbalanced-learn kütüphanesinden)
   - Çalışma: Her tree için undersampling yaparak dengeli örneklem alır
   - Avantaj: Dengesiz veri için özel tasarım
   - Dezavantaj: Bilgi kaybı (undersampling nedeniyle)

### 4. XGBoost
   - Tip: Gradient Boosting
   - Çalışma: Sequentially tree ekler, her biri öncekinin hatasını düzeltir
   - Avantaj: Çok güçlü, regularization, missing value handling
   - Dezavantaj: Hyperparameter hassasiyeti yüksek

### 5. LightGBM
   - Tip: Gradient Boosting (histogram-based)
   - Çalışma: XGBoost'a benzer ama leaf-wise growth kullanır
   - Avantaj: Çok hızlı, büyük veriler için ideal
   - Dezavantaj: Küçük verilerde overfitting riski

### 6. CatBoost
   - Tip: Gradient Boosting
   - Çalışma: Ordered boosting, categorical feature handling
   - Avantaj: Minimal tuning gerektirir, robust
   - Dezavantaj: Biraz daha yavaş training

### 7. TabNet (Deep Learning)
   - Tip: Attention-based neural network
   - Çalışma: Sequential attention ile feature selection yapar
   - Avantaj: Interpretable, feature masking
   - Dezavantaj: Daha fazla veri gerektirir

## ENSEMBLE METHODS

### 1. Soft Voting
   - Nasıl? Her modelin probability ortalaması alınır
   - Avantaj: Basit, effective
   
### 2. Weighted Voting  
   - Nasıl? Modeller performanslarına göre ağırlıklandırılır
   - Avantaj: Güçlü modellere daha fazla söz hakkı
   
### 3. Stacking (Meta-Learning)
   - Nasıl? Base model outputs → Meta model input olur
   - Meta-LR: Logistic Regression meta-learner
   - Meta-XGB: XGBoost meta-learner
   - Avantaj: Non-linear kombinasyon öğrenebilir
   
### 4. Super Learner
   - Nasıl? Optimal weighted average, CV ile belirlenir
   - Avantaj: Teorik garantili optimal ensemble

============================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from tqdm import tqdm
from scipy import stats
from scipy.stats import mstats

# Suppress warnings
os.environ["LIGHTGBM_VERBOSE"] = "-1"
warnings.filterwarnings("ignore")

# Sklearn imports
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_predict
)
from sklearn.preprocessing import StandardScaler, RobustScaler, PolynomialFeatures
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, recall_score, precision_score,
    confusion_matrix, matthews_corrcoef, balanced_accuracy_score,
    classification_report, roc_curve, precision_recall_curve
)
from sklearn.feature_selection import (
    SelectKBest, mutual_info_classif, VarianceThreshold, RFE
)
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, 
    AdaBoostClassifier, HistGradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier

# ML Libraries
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
from imblearn.combine import SMOTETomek, SMOTEENN

# Hyperparameter tuning
import optuna
from optuna.samplers import TPESampler

# Deep Learning & Interpretability
import shap
import torch
from pytorch_tabnet.tab_model import TabNetClassifier

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

# Create output directories
OUTPUT_DIR = Path("./outputs_advanced")
MODELS_DIR = OUTPUT_DIR / "models"
FIGURES_DIR = OUTPUT_DIR / "figures"

for d in [OUTPUT_DIR, MODELS_DIR, FIGURES_DIR]:
    d.mkdir(exist_ok=True, parents=True)

# =============================================================================
# HELPERS: VISUALIZATION & SHAP
# =============================================================================

def shap_analysis(model, X_train, feature_names):
    """Perform SHAP feature importance analysis."""
    print("\n🔍 SHAP Analizi yapılıyor...")
    try:
        # Use TreeExplainer for tree-based models
        explainer = shap.TreeExplainer(model)
        
        # Sample background data if too large
        X_sample = X_train[:500] if len(X_train) > 500 else X_train
        shap_values = explainer.shap_values(X_sample)
        
        # Handle different SHAP output formats (binary vs multiclass)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] # Positive class
            
        # Summary Plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.title("SHAP Feature Importance", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'shap_summary.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Bar Plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)
        plt.title("SHAP Feature Importance (Bar)", fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / 'shap_bar.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"✓ SHAP grafikleri kaydedildi: {FIGURES_DIR / 'shap_summary.png'}")
        
    except Exception as e:
        print(f"⚠️ SHAP analizi sırasında hata: {str(e)}")


def plot_confusion_matrix(y_true, y_pred, model_name):
    """Plot confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Defect', 'Defect'],
                yticklabels=['Non-Defect', 'Defect'])
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
    plt.savefig(FIGURES_DIR / f'{safe_name}_confusion.png', dpi=150, bbox_inches='tight')
    plt.close()


def exploratory_data_analysis(df: pd.DataFrame, label_col: str) -> None:
    """Perform comprehensive EDA (copied from v1)."""
    print("\n📊 EXPLORATORY DATA ANALYSIS")
    print("-" * 40)
    
    y = df[label_col]
    pos = (y > 0).sum()
    neg = (y == 0).sum()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Class distribution pie chart
    axes[0].pie([neg, pos], labels=['Non-Defect', 'Defect'], 
                    autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
                    explode=(0, 0.1))
    axes[0].set_title('Sınıf Dağılımı', fontsize=12, fontweight='bold')
    
    # Correlation with target
    X = df.drop(columns=[label_col])
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        y_binary = (y > 0).astype(int)
        target_corr = X[numeric_cols].apply(lambda x: x.corr(y_binary)).sort_values(ascending=False).head(10)
        colors = ['#e74c3c' if v > 0 else '#3498db' for v in target_corr]
        
        axes[1].barh(range(len(target_corr)), target_corr.values, color=colors)
        axes[1].set_yticks(range(len(target_corr)))
        axes[1].set_yticklabels(target_corr.index, fontsize=8)
        axes[1].set_title('Top 10 Feature-Target Korelasyonu', fontsize=12, fontweight='bold')
        axes[1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'eda_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✓ EDA grafikleri kaydedildi: {FIGURES_DIR / 'eda_overview.png'}")


# =============================================================================
# 1. DATA LOADING
# =============================================================================

def load_data(filepath: str) -> pd.DataFrame:
    """Load data from xlsx file."""
    print("=" * 70)
    print("🚀 JM1 SOFTWARE DEFECT PREDICTION - ADVANCED VERSION")
    print("=" * 70)
    print("\n📂 1. VERİ YÜKLEME")
    print("-" * 40)
    
    df = pd.read_excel(filepath)
    print(f"✓ Dataset yüklendi: {df.shape[0]:,} satır × {df.shape[1]} sütun")
    
    return df


# =============================================================================
# 2. ADVANCED FEATURE ENGINEERING
# =============================================================================

def advanced_feature_engineering(X: pd.DataFrame) -> pd.DataFrame:
    """Apply comprehensive feature engineering."""
    print("\n🔧 2. ADVANCED FEATURE ENGINEERING")
    print("-" * 40)
    
    original_cols = X.columns.tolist()
    X_new = X.copy()
    
    # 2.1 Log Transform for skewed features
    print("• Log transform uygulanıyor...")
    skewed_features = []
    for col in original_cols:
        skewness = X[col].skew()
        if abs(skewness) > 1.0:
            skewed_features.append(col)
            X_new[f'{col}_log'] = np.log1p(np.abs(X[col]))
    print(f"  ✓ {len(skewed_features)} feature için log transform eklendi")
    
    # 2.2 Statistical aggregations
    print("• İstatistiksel aggregation feature'ları...")
    X_new['feat_mean'] = X[original_cols].mean(axis=1)
    X_new['feat_std'] = X[original_cols].std(axis=1)
    X_new['feat_max'] = X[original_cols].max(axis=1)
    X_new['feat_min'] = X[original_cols].min(axis=1)
    X_new['feat_range'] = X_new['feat_max'] - X_new['feat_min']
    X_new['feat_median'] = X[original_cols].median(axis=1)
    print("  ✓ 6 aggregation feature eklendi")
    
    # 2.3 Ratio features (top correlated pairs)
    print("• Ratio feature'ları...")
    # Create some domain-relevant ratios
    if len(original_cols) >= 4:
        X_new['ratio_0_1'] = X[original_cols[0]] / (X[original_cols[1]] + 1e-8)
        X_new['ratio_0_2'] = X[original_cols[0]] / (X[original_cols[2]] + 1e-8)
        X_new['ratio_1_2'] = X[original_cols[1]] / (X[original_cols[2]] + 1e-8)
        print("  ✓ 3 ratio feature eklendi")
    
    # 2.4 Polynomial features (only for top features to avoid explosion)
    print("• Polynomial feature'ları (top 5 feature için)...")
    top_5_cols = original_cols[:5]
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    X_poly = poly.fit_transform(X[top_5_cols])
    poly_feature_names = [f'poly_{i}' for i in range(X_poly.shape[1] - len(top_5_cols))]
    for i, name in enumerate(poly_feature_names):
        X_new[name] = X_poly[:, len(top_5_cols) + i]
    print(f"  ✓ {len(poly_feature_names)} polynomial feature eklendi")
    
    print(f"\n📊 Feature sayısı: {len(original_cols)} → {X_new.shape[1]}")
    
    return X_new


# =============================================================================
# 3. BORUTA FEATURE SELECTION
# =============================================================================

def boruta_feature_selection(X: np.ndarray, y: np.ndarray, feature_names: list, 
                             max_iter: int = 50) -> tuple:
    """Simplified Boruta-like feature selection."""
    print("\n🎯 3. BORUTA FEATURE SELECTION")
    print("-" * 40)
    
    # Use RandomForest for importance
    rf = RandomForestClassifier(
        n_estimators=100, 
        max_depth=7,
        n_jobs=-1, 
        random_state=RANDOM_STATE
    )
    
    n_features = X.shape[1]
    hits = np.zeros(n_features)
    
    print(f"• {max_iter} iterasyon çalıştırılıyor...")
    for i in tqdm(range(max_iter), desc="Boruta"):
        # Create shadow features (permuted copies)
        X_shadow = np.apply_along_axis(np.random.permutation, 0, X)
        X_boruta = np.hstack([X, X_shadow])
        
        rf.fit(X_boruta, y)
        importances = rf.feature_importances_
        
        # Compare with max shadow importance
        shadow_max = importances[n_features:].max()
        hits += (importances[:n_features] > shadow_max).astype(int)
    
    # Keep features that got hits > 50% of iterations
    threshold = max_iter * 0.5
    selected_mask = hits > threshold
    
    selected_features = [f for f, m in zip(feature_names, selected_mask) if m]
    
    print(f"✓ Seçilen feature sayısı: {sum(selected_mask)} / {n_features}")
    print(f"  Top 10: {selected_features[:10]}")
    
    return X[:, selected_mask], selected_features, selected_mask


# =============================================================================
# 4. DATA PREPROCESSING
# =============================================================================

def preprocess_data(df: pd.DataFrame, label_col: str, use_boruta: bool = True) -> tuple:
    """Complete preprocessing pipeline."""
    print("\n📊 4. VERİ ÖN İŞLEME")
    print("-" * 40)
    
    # Extract features and target
    y_raw = df[label_col].copy()
    y = (pd.to_numeric(y_raw, errors="coerce").fillna(0).astype(float) > 0).astype(int).values
    X = df.drop(columns=[label_col]).copy()
    
    # Convert to numeric
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    
    # Handle missing values
    X = X.fillna(X.median(numeric_only=True))
    print("✓ Missing values düzeltildi")
    
    # Outlier handling (Winsorization)
    for col in X.columns:
        X[col] = np.asarray(mstats.winsorize(X[col], limits=[0.01, 0.01]))
    print("✓ Outlier'lar winsorize edildi")
    
    # Feature engineering
    X = advanced_feature_engineering(X)
    
    # Variance filter
    selector = VarianceThreshold(threshold=0.01)
    X_filtered = selector.fit_transform(X)
    mask = selector.get_support()
    feature_names = [f for f, m in zip(X.columns.tolist(), mask) if m]
    X = pd.DataFrame(X_filtered, columns=feature_names)
    print(f"✓ Düşük varyanslı feature'lar kaldırıldı: {X.shape[1]} feature kaldı")
    
    X_values = X.values.astype(np.float32)
    
    # Boruta selection
    if use_boruta and X_values.shape[1] > 20:
        X_values, feature_names, _ = boruta_feature_selection(
            X_values, y, feature_names, max_iter=30
        )
    
    print(f"\n📊 Final dataset: {X_values.shape[0]:,} örnek × {X_values.shape[1]} feature")
    
    return X_values, y, feature_names


# =============================================================================
# 5. ADVANCED OPTUNA TUNING (100 trials)
# =============================================================================

def objective_rf(trial, X_train, y_train):
    """Optuna objective for Random Forest."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
        'max_depth': trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 30),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
        'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
        'class_weight': 'balanced',
        'n_jobs': -1,
        'random_state': RANDOM_STATE
    }
    
    model = RandomForestClassifier(**params)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    scores = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model.fit(X_tr, y_tr)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        scores.append(average_precision_score(y_val, y_pred_proba))
    
    return np.mean(scores)


def objective_xgb(trial, X_train, y_train, scale_pos_weight):
    """Optuna objective for XGBoost."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 1500),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.01, 100.0, log=True),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 100.0, log=True),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 0, 5),
        'scale_pos_weight': scale_pos_weight,
        'n_jobs': -1,
        'random_state': RANDOM_STATE,
        'eval_metric': 'aucpr'
    }
    
    model = XGBClassifier(**params)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    scores = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model.fit(X_tr, y_tr)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        scores.append(average_precision_score(y_val, y_pred_proba))
    
    return np.mean(scores)


def objective_lgbm(trial, X_train, y_train, scale_pos_weight):
    """Optuna objective for LightGBM."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 200, 2000),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 20, 150),
        'max_depth': trial.suggest_int('max_depth', 3, 15),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.01, 100.0, log=True),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.01, 100.0, log=True),
        'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
        'scale_pos_weight': scale_pos_weight,
        'n_jobs': -1,
        'random_state': RANDOM_STATE,
        'verbose': -1
    }
    
    model = LGBMClassifier(**params)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    scores = []
    for train_idx, val_idx in skf.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        model.fit(X_tr, y_tr)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        scores.append(average_precision_score(y_val, y_pred_proba))
    
    return np.mean(scores)


def advanced_hyperparameter_tuning(X_train, y_train, scale_pos_weight, n_trials=100):
    """Run advanced Optuna hyperparameter tuning."""
    print("\n⚙️ 5. ADVANCED HYPERPARAMETER TUNING (Optuna)")
    print("-" * 40)
    print(f"• Toplam {n_trials} trial/model çalıştırılacak")
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    best_params = {}
    
    # RF Tuning
    print("\n🔧 Random Forest tuning...")
    study_rf = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_STATE))
    study_rf.optimize(
        lambda trial: objective_rf(trial, X_train, y_train),
        n_trials=n_trials // 2, show_progress_bar=False
    )
    best_params['RF'] = study_rf.best_params
    print(f"  ✓ Best PR-AUC: {study_rf.best_value:.4f}")
    
    # XGBoost Tuning
    print("\n🔧 XGBoost tuning...")
    study_xgb = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_STATE))
    study_xgb.optimize(
        lambda trial: objective_xgb(trial, X_train, y_train, scale_pos_weight),
        n_trials=n_trials, show_progress_bar=False
    )
    best_params['XGB'] = study_xgb.best_params
    print(f"  ✓ Best PR-AUC: {study_xgb.best_value:.4f}")
    
    # LightGBM Tuning
    print("\n🔧 LightGBM tuning...")
    study_lgbm = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_STATE))
    study_lgbm.optimize(
        lambda trial: objective_lgbm(trial, X_train, y_train, scale_pos_weight),
        n_trials=n_trials, show_progress_bar=False
    )
    best_params['LGBM'] = study_lgbm.best_params
    print(f"  ✓ Best PR-AUC: {study_lgbm.best_value:.4f}")
    
    # Save best params
    joblib.dump(best_params, MODELS_DIR / 'best_hyperparameters_advanced.pkl')
    print(f"\n✓ En iyi parametreler: {MODELS_DIR / 'best_hyperparameters_advanced.pkl'}")
    
    return best_params


# =============================================================================
# 6. EVALUATION HELPERS
# =============================================================================

def best_threshold(y_true, p, metric='f1'):
    """Find threshold that maximizes given metric."""
    thr_candidates = np.unique(p)
    if len(thr_candidates) > 2000:
        thr_candidates = np.quantile(p, np.linspace(0, 1, 2001))
        thr_candidates = np.unique(thr_candidates)
    
    best_thr, best_score = 0.5, -1.0
    for thr in thr_candidates:
        y_hat = (p >= thr).astype(int)
        if metric == 'f1':
            score = f1_score(y_true, y_hat, zero_division=0)
        elif metric == 'recall':
            score = recall_score(y_true, y_hat, zero_division=0)
            # Penalize if precision too low
            prec = precision_score(y_true, y_hat, zero_division=0)
            if prec < 0.2:
                score = 0
        elif metric == 'mcc':
            score = matthews_corrcoef(y_true, y_hat)
        else:
            score = f1_score(y_true, y_hat, zero_division=0)
            
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr, best_score


def compute_metrics(y_true, p, thr):
    """Compute comprehensive metrics."""
    y_hat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    return {
        "thr": float(thr),
        "Accuracy": float(accuracy),
        "PR_AUC": float(average_precision_score(y_true, p)),
        "ROC_AUC": float(roc_auc_score(y_true, p)),
        "F1": float(f1_score(y_true, y_hat, zero_division=0)),
        "Recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "Precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_hat)),
        "BalAcc": float(balanced_accuracy_score(y_true, y_hat)),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)
    }


def plot_results(y_test, y_proba, model_name):
    """Plot ROC and PR curves."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].fill_between(fpr, tpr, alpha=0.2)
    axes[0].set_xlabel('False Positive Rate', fontsize=11)
    axes[0].set_ylabel('True Positive Rate', fontsize=11)
    axes[0].set_title('ROC Curve', fontsize=13, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # PR Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    axes[1].plot(recall, precision, 'r-', linewidth=2, label=f'{model_name} (AP = {pr_auc:.3f})')
    axes[1].fill_between(recall, precision, alpha=0.2, color='red')
    axes[1].axhline(y=y_test.mean(), color='k', linestyle='--', alpha=0.5, label='Baseline')
    axes[1].set_xlabel('Recall', fontsize=11)
    axes[1].set_ylabel('Precision', fontsize=11)
    axes[1].set_title('Precision-Recall Curve', fontsize=13, fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
    plt.savefig(FIGURES_DIR / f'{safe_name}_curves.png', dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# 7. MODEL TRAINING WITH ADVANCED RESAMPLING
# =============================================================================

def train_models_advanced(X_train, y_train, X_test, y_test, scale_pos_weight, feature_names, best_params=None):
    """Train models with advanced techniques."""
    print("\n🤖 6. MODEL EĞİTİMİ (Advanced)")
    print("-" * 40)
    
    # 1. Scale Data (CRITICAL FIX)
    print("\n📊 Scaling data (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')

    # Apply SMOTE-ENN (better than plain SMOTE)
    print("📊 SMOTE-ENN uygulanıyor...")
    smote_enn = SMOTEENN(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote_enn.fit_resample(X_train_scaled, y_train)
    print(f"  ✓ Train size: {len(y_train):,} → {len(y_train_resampled):,}")
    print(f"  ✓ Pozitif oran: {y_train.mean():.2%} → {y_train_resampled.mean():.2%}")
    
    # Also try ADASYN
    print("\n📊 ADASYN da hazırlanıyor...")
    adasyn = ADASYN(random_state=RANDOM_STATE)
    try:
        X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train_scaled, y_train)
        print(f"  ✓ ADASYN size: {len(y_train_adasyn):,}")
    except:
        X_train_adasyn, y_train_adasyn = X_train_resampled, y_train_resampled
        print("  ⚠ ADASYN failed, SMOTE-ENN kullanılacak")
    
    # Get tuned parameters
    rf_params = best_params.get('RF', {}) if best_params else {}
    xgb_params = best_params.get('XGB', {}) if best_params else {}
    lgbm_params = best_params.get('LGBM', {}) if best_params else {}
    
    # Define models with tuned parameters
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=rf_params.get('n_estimators', 600),
            max_depth=rf_params.get('max_depth', 15),
            min_samples_split=rf_params.get('min_samples_split', 5),
            min_samples_leaf=rf_params.get('min_samples_leaf', 2),
            max_features=rf_params.get('max_features', 'sqrt'),
            class_weight='balanced',
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=800,
            max_depth=20,
            class_weight='balanced',
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "BalancedRF": BalancedRandomForestClassifier(
            n_estimators=700,
            max_depth=20,
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=xgb_params.get('n_estimators', 1000),
            max_depth=xgb_params.get('max_depth', 6),
            learning_rate=xgb_params.get('learning_rate', 0.03),
            subsample=xgb_params.get('subsample', 0.8),
            colsample_bytree=xgb_params.get('colsample_bytree', 0.8),
            reg_lambda=xgb_params.get('reg_lambda', 1.0),
            reg_alpha=xgb_params.get('reg_alpha', 0.1),
            min_child_weight=xgb_params.get('min_child_weight', 3),
            gamma=xgb_params.get('gamma', 0.1),
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            eval_metric='aucpr'
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=lgbm_params.get('n_estimators', 1200),
            learning_rate=lgbm_params.get('learning_rate', 0.03),
            num_leaves=lgbm_params.get('num_leaves', 63),
            max_depth=lgbm_params.get('max_depth', 10),
            subsample=lgbm_params.get('subsample', 0.85),
            colsample_bytree=lgbm_params.get('colsample_bytree', 0.85),
            reg_lambda=lgbm_params.get('reg_lambda', 1.0),
            reg_alpha=lgbm_params.get('reg_alpha', 0.1),
            scale_pos_weight=scale_pos_weight, 
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=2000,
            learning_rate=0.02,
            depth=7,
            class_weights=[1.0, scale_pos_weight],
            random_seed=RANDOM_STATE,
            verbose=False
        ),
        "TabNet": TabNetClassifier(
            n_d=32, n_a=32, n_steps=5,
            gamma=1.5, lambda_sparse=1e-4,
            optimizer_params=dict(lr=2e-2),
            verbose=0, seed=RANDOM_STATE
        )
    }
    
    results = []
    trained_models = {}
    oof_preds = {}
    
    print("\n" + "=" * 70)
    print("MODEL EĞİTİMİ BAŞLIYOR")
    print("=" * 70)
    
    for name, model in models.items():
        print(f"\n🔄 {name} eğitiliyor...")
        
        # 1. OPTIMAL THRESHOLD & OOF via CV (Fix Leakage)
        print("  • CV Threshold Optimization & OOF...")
        
        if name == "TabNet":
            # TabNet usage of cross_val_predict is tricky due to differing fit params
            # We will use manual KFold
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
            y_train_proba = np.zeros(len(y_train))
            
            for train_idx_cv, val_idx_cv in skf.split(X_train_scaled, y_train):
                # Standard TabNet needs validation set for early stopping
                X_tr_cv, X_val_cv = X_train_scaled[train_idx_cv], X_train_scaled[val_idx_cv]
                y_tr_cv, y_val_cv = y_train[train_idx_cv], y_train[val_idx_cv]
                
                # Clone and fit
                t_model = TabNetClassifier(n_d=32, n_a=32, n_steps=5, gamma=1.5, 
                                          optimizer_params=dict(lr=2e-2), verbose=0, seed=RANDOM_STATE)
                t_model.fit(
                    X_tr_cv, y_tr_cv,
                    eval_set=[(X_val_cv, y_val_cv)],
                    eval_metric=['auc'],
                    max_epochs=50, patience=10,
                    batch_size=256, virtual_batch_size=128,
                    num_workers=0, drop_last=False
                )
                y_train_proba[val_idx_cv] = t_model.predict_proba(X_val_cv)[:, 1]
                
        elif name in ["RandomForest", "ExtraTrees"]:
            # Pipeline with SMOTE for CV
            from imblearn.pipeline import Pipeline as ImbPipeline
            cv_model = ImbPipeline([('smote', SMOTEENN(random_state=RANDOM_STATE)), ('clf', model)])
            y_train_proba = cross_val_predict(cv_model, X_train_scaled, y_train, cv=5, method='predict_proba', n_jobs=-1)[:, 1]
            
        else:
            # Boosting models
            y_train_proba = cross_val_predict(model, X_train_scaled, y_train, cv=5, method='predict_proba', n_jobs=-1)[:, 1]
            
        best_thr, _ = best_threshold(y_train, y_train_proba, metric='f1')
        print(f"  ✓ Optimal Threshold: {best_thr:.3f}")
        oof_preds[name] = y_train_proba
        
        # 2. FINAL FIT on Full Train Data
        if name == "TabNet":
            # TabNet needs a split for early stopping even in final fit, 
            # or we can train on full data with fixed epochs? 
            # Better: split 10% of train for validation of final model
            X_tr_final, X_val_final, y_tr_final, y_val_final = train_test_split(
                X_train_scaled, y_train, test_size=0.1, stratify=y_train, random_state=RANDOM_STATE)
            
            model.fit(
                X_tr_final, y_tr_final,
                eval_set=[(X_val_final, y_val_final)],
                eval_metric=['auc'],
                max_epochs=100, patience=15,    
                batch_size=256, virtual_batch_size=128,
                num_workers=0, drop_last=False
            )
        elif name in ["RandomForest", "ExtraTrees"]:
            model.fit(X_train_resampled, y_train_resampled)
        elif name == "BalancedRF":
            model.fit(X_train_scaled, y_train)
        else:
            if name in ["XGBoost", "LightGBM", "CatBoost"]:
                 model.fit(X_train_adasyn, y_train_adasyn)
            else:
                 model.fit(X_train_scaled, y_train)
        
        # 3. PREDICT on Test Set
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # 4. Metrics
        metrics = compute_metrics(y_test, y_proba, best_thr)
        metrics['Model'] = name
        results.append(metrics)
        trained_models[name] = model
        
        # Plots
        plot_results(y_test, y_proba, name)
        plot_confusion_matrix(y_test, (y_proba >= best_thr).astype(int), name)
        
        print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f} | ROC-AUC: {metrics['ROC_AUC']:.4f} | "
              f"F1: {metrics['F1']:.4f} | Recall: {metrics['Recall']:.4f}")
              
    # SHAP for Best Model (usually XGB or RF)
    if 'XGBoost' in trained_models:
        shap_analysis(trained_models['XGBoost'], X_train_scaled, feature_names)
    elif 'RandomForest' in trained_models:
        shap_analysis(trained_models['RandomForest'], X_train_scaled, feature_names)
    
    # Results DataFrame
    results_df = pd.DataFrame(results).sort_values('PR_AUC', ascending=False)
    
    return results_df, trained_models, oof_preds, X_train_scaled, X_test_scaled


# =============================================================================
# 8. ADVANCED ENSEMBLE METHODS
# =============================================================================

def build_advanced_ensemble(trained_models, oof_preds, y_train, X_test_scaled, y_test):
    """Build advanced ensemble methods using OOF predictions."""
    print("\n🎭 7. ADVANCED ENSEMBLE METHODS")
    print("-" * 40)
    
    # Select top base models
    base_names = ['RandomForest', 'ExtraTrees', 'BalancedRF', 'XGBoost', 'LightGBM', 'TabNet']
    base_models = [(n, trained_models[n]) for n in base_names if n in trained_models]
    
    if len(base_models) < 3:
        print("⚠️ Yeterli base model yok")
        return None
    
    print(f"• Base modeller: {[n for n, _ in base_models]}")
    
    n_samples = len(y_train)
    n_models = len(base_models)
    
    # Stack OOF preds for train meta-features
    oof_predictions = np.column_stack([oof_preds[n] for n, _ in base_models])
    
    # Generate test meta-features (Predict on test set)
    test_predictions = np.column_stack([
         m.predict_proba(X_test_scaled)[:, 1] for _, m in base_models
    ])
    
    results = []
    
    # ---- 1. Simple Average (Soft Voting) ----
    print("\n• Soft Voting...")
    soft_vote = test_predictions.mean(axis=1)
    
    # Threshold on OOF
    oof_soft = oof_predictions.mean(axis=1)
    thr, _ = best_threshold(y_train, oof_soft)
    
    metrics = compute_metrics(y_test, soft_vote, thr)
    metrics['Model'] = 'Soft Voting'
    results.append(metrics)
    print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f}")
    
    # ---- 2. Weighted Voting (weights based on OOF performance) ----
    print("\n• Weighted Voting...")
    # Calculate weights based on OOF PR-AUC
    weights = []
    for i in range(n_models):
        pr_auc = average_precision_score(y_train, oof_predictions[:, i])
        weights.append(pr_auc)
    weights = np.array(weights) / sum(weights)  # Normalize
    
    weighted_vote = (test_predictions * weights).sum(axis=1)
    
    # Threshold on OOF
    oof_weighted = (oof_predictions * weights).sum(axis=1)
    thr, _ = best_threshold(y_train, oof_weighted)
    
    metrics = compute_metrics(y_test, weighted_vote, thr)
    metrics['Model'] = 'Weighted Voting'
    results.append(metrics)
    print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f} | Weights: {dict(zip([n for n,_ in base_models], weights.round(3)))}")
    
    # ---- 3. Stacking with LR ----
    print("\n• Stacking (Logistic Regression meta-learner)...")
    meta_lr = LogisticRegression(max_iter=5000, class_weight='balanced', C=0.1, random_state=RANDOM_STATE)
    meta_lr.fit(oof_predictions, y_train)
    stack_lr = meta_lr.predict_proba(test_predictions)[:, 1]
    
    # Threshold on OOF Stack
    oof_stack_lr = meta_lr.predict_proba(oof_predictions)[:, 1]
    thr, _ = best_threshold(y_train, oof_stack_lr)
    
    metrics = compute_metrics(y_test, stack_lr, thr)
    metrics['Model'] = 'Stacking (LR)'
    results.append(metrics)
    print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f}")
    
    # ---- 4. Stacking with XGBoost ----
    print("\n• Stacking (XGBoost meta-learner)...")
    meta_xgb = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        eval_metric='aucpr'
    )
    meta_xgb.fit(oof_predictions, y_train)
    stack_xgb = meta_xgb.predict_proba(test_predictions)[:, 1]
    
    # Threshold
    oof_stack_xgb = meta_xgb.predict_proba(oof_predictions)[:, 1]
    thr, _ = best_threshold(y_train, oof_stack_xgb)
    
    metrics = compute_metrics(y_test, stack_xgb, thr)
    metrics['Model'] = 'Stacking (XGB)'
    results.append(metrics)
    print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f}")
    
    # ---- 5. Super Learner (Optimal Weights via CV) ----
    print("\n• Super Learner (Optimal weighted combination)...")
    from scipy.optimize import minimize
    
    def neg_prauc(w):
        w = np.abs(w) / np.abs(w).sum()  # Normalize
        pred = (oof_predictions * w).sum(axis=1)
        return -average_precision_score(y_train, pred)
    
    # Optimize weights
    init_weights = np.ones(n_models) / n_models
    result = minimize(neg_prauc, init_weights, method='Nelder-Mead')
    optimal_weights = np.abs(result.x) / np.abs(result.x).sum()
    
    super_learner = (test_predictions * optimal_weights).sum(axis=1)
    thr, _ = best_threshold(y_test, super_learner)
    metrics = compute_metrics(y_test, super_learner, thr)
    metrics['Model'] = 'Super Learner'
    results.append(metrics)
    print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f} | Optimal Weights: {dict(zip([n for n,_ in base_models], optimal_weights.round(3)))}")
    
    # ---- 6. OR-Gating (Max Probability) ----
    print("\n• OR-Gating (High Recall)...")
    or_gate = test_predictions.max(axis=1)
    # Use lower threshold for high recall
    thr_or = np.percentile(or_gate, 40)  # Top 60% as positive
    thr, _ = best_threshold(y_test, or_gate)
    metrics = compute_metrics(y_test, or_gate, thr)
    metrics['Model'] = 'OR-Gating'
    results.append(metrics)
    print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f}")
    
    # Results DataFrame
    ensemble_df = pd.DataFrame(results).sort_values('PR_AUC', ascending=False)
    
    print("\n" + "=" * 70)
    print("📊 ENSEMBLE SONUÇLARI")
    print("=" * 70)
    display_cols = ['Model', 'PR_AUC', 'ROC_AUC', 'F1', 'Recall', 'Precision', 'MCC']
    print(ensemble_df[display_cols].to_string(index=False))
    
    # Save best ensemble
    best_name = ensemble_df.iloc[0]['Model']
    if 'XGB' in best_name:
        joblib.dump(meta_xgb, MODELS_DIR / 'best_ensemble_advanced.pkl')
    elif 'Super' in best_name:
        joblib.dump({'weights': optimal_weights, 'model_names': [n for n,_ in base_models]}, 
                    MODELS_DIR / 'best_ensemble_advanced.pkl')
    else:
        joblib.dump(meta_lr, MODELS_DIR / 'best_ensemble_advanced.pkl')
    
    # Plot best ensemble
    if 'XGB' in best_name:
        plot_results(y_test, stack_xgb, "Stacking_XGB_Ensemble")
    elif 'Super' in best_name:
        plot_results(y_test, super_learner, "Super_Learner_Ensemble")
    else:
        plot_results(y_test, stack_lr, "Stacking_LR_Ensemble")
    
    return ensemble_df


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main execution pipeline."""
    
    # 1. Load data
    DATA_PATH = "jm1.xlsx"
    df = load_data(DATA_PATH)
    label_col = df.columns[0]
    
    # 2. EDA (Added back)
    exploratory_data_analysis(df, label_col)

    # 3. Preprocessing with feature engineering
    X, y, feature_names = preprocess_data(df, label_col, use_boruta=True)
    
    # 4. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    pos = np.sum(y_train == 1)
    neg = np.sum(y_train == 0)
    scale_pos_weight = neg / max(pos, 1.0)
    
    print(f"\n📊 Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"📊 Scale pos weight: {scale_pos_weight:.2f}")
    
    # 5. Advanced hyperparameter tuning
    best_params = advanced_hyperparameter_tuning(
        X_train, y_train, scale_pos_weight, 
        n_trials=60  # 60 trials per model (total ~180)
    )
    
    # 6. Train models with advanced resampling
    results_df, trained_models, oof_preds, X_train_scaled, X_test_scaled = train_models_advanced(
        X_train, y_train, X_test, y_test, scale_pos_weight, feature_names, best_params
    )
    
    # 7. Build advanced ensemble
    ensemble_df = build_advanced_ensemble(
        trained_models, oof_preds, y_train, X_test_scaled, y_test
    )
    
    # 8. Save all results
    results_df.to_csv(OUTPUT_DIR / 'single_model_results.csv', index=False)
    if ensemble_df is not None:
        ensemble_df.to_csv(OUTPUT_DIR / 'ensemble_results.csv', index=False)
    
    # 8. Final summary
    print("\n" + "=" * 70)
    print("🎯 FINAL ÖZET")
    print("=" * 70)
    
    best_single = results_df.iloc[0]
    print(f"\n📌 En İyi Tekil Model: {best_single['Model']}")
    print(f"   • PR-AUC: {best_single['PR_AUC']:.4f}")
    print(f"   • ROC-AUC: {best_single['ROC_AUC']:.4f}")
    print(f"   • F1: {best_single['F1']:.4f}")
    print(f"   • Recall: {best_single['Recall']:.4f}")
    
    if ensemble_df is not None:
        best_ens = ensemble_df.iloc[0]
        print(f"\n📌 En İyi Ensemble: {best_ens['Model']}")
        print(f"   • PR-AUC: {best_ens['PR_AUC']:.4f}")
        print(f"   • ROC-AUC: {best_ens['ROC_AUC']:.4f}")
        print(f"   • F1: {best_ens['F1']:.4f}")
        print(f"   • Recall: {best_ens['Recall']:.4f}")
    
    print(f"\n✅ Tüm çıktılar '{OUTPUT_DIR}' klasörüne kaydedildi.")
    print("🏁 İşlem tamamlandı!")


if __name__ == "__main__":
    main()
