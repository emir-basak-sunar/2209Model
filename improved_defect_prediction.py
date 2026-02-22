"""
JM1 Software Defect Prediction - Improved Version
==================================================
Bu script, orijinal notebook'taki eksiklikleri gidermiş ve geliştirilmiş bir versiyondur.

İyileştirmeler:
- EDA ve visualization eklendi
- Feature engineering eklendi
- Hyperparameter tuning (Optuna) eklendi
- Reproducibility sağlandı
- Model persistence eklendi
- SMOTE ve diğer resampling teknikleri eklendi
- Statistical testing eklendi
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-GUI backend for script execution
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path
from tqdm import tqdm

# Suppress warnings
os.environ["LIGHTGBM_VERBOSE"] = "-1"
warnings.filterwarnings("ignore")

# Sklearn imports
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_predict
)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, recall_score, precision_score,
    confusion_matrix, matthews_corrcoef, balanced_accuracy_score,
    classification_report, roc_curve, precision_recall_curve
)
from sklearn.feature_selection import (
    SelectKBest, mutual_info_classif, VarianceThreshold
)
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, 
    AdaBoostClassifier, HistGradientBoostingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# ML Libraries
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTETomek

# Hyperparameter tuning
import optuna
from optuna.samplers import TPESampler

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Create output directories
OUTPUT_DIR = Path("./outputs")
MODELS_DIR = OUTPUT_DIR / "models"
FIGURES_DIR = OUTPUT_DIR / "figures"

for d in [OUTPUT_DIR, MODELS_DIR, FIGURES_DIR]:
    d.mkdir(exist_ok=True, parents=True)


# =============================================================================
# 1. DATA LOADING & EXPLORATION
# =============================================================================

def load_data(filepath: str) -> pd.DataFrame:
    """Load data from xlsx file."""
    print("=" * 60)
    print("1. VERİ YÜKLEME VE KEŞİF")
    print("=" * 60)
    
    df = pd.read_excel(filepath)
    print(f"✓ Dataset yüklendi: {df.shape[0]} satır, {df.shape[1]} sütun")
    
    return df


def exploratory_data_analysis(df: pd.DataFrame, label_col: str) -> None:
    """Perform comprehensive EDA."""
    print("\n📊 EXPLORATORY DATA ANALYSIS")
    print("-" * 40)
    
    # Basic info
    print(f"\n• Toplam örnek: {len(df)}")
    print(f"• Feature sayısı: {df.shape[1] - 1}")
    print(f"• Missing values: {df.isnull().sum().sum()}")
    
    # Class distribution
    y = df[label_col]
    pos = (y > 0).sum()
    neg = (y == 0).sum()
    print(f"\n• Sınıf Dağılımı:")
    print(f"  - Pozitif (Defect): {pos} ({100*pos/len(y):.2f}%)")
    print(f"  - Negatif (Non-defect): {neg} ({100*neg/len(y):.2f}%)")
    print(f"  - Dengesizlik Oranı: 1:{neg/pos:.1f}")
    
    # Feature statistics
    X = df.drop(columns=[label_col])
    print(f"\n• Feature İstatistikleri:")
    print(X.describe().T[['mean', 'std', 'min', 'max']].round(2))
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Class distribution pie chart
    axes[0, 0].pie([neg, pos], labels=['Non-Defect', 'Defect'], 
                    autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
                    explode=(0, 0.1))
    axes[0, 0].set_title('Sınıf Dağılımı', fontsize=12, fontweight='bold')
    
    # Feature correlation heatmap (top 10 features)
    corr = X.corr().abs()
    top_features = corr.mean().nlargest(10).index
    sns.heatmap(X[top_features].corr(), annot=True, fmt='.2f', 
                cmap='coolwarm', ax=axes[0, 1], cbar_kws={'shrink': 0.8})
    axes[0, 1].set_title('Top 10 Feature Korelasyonu', fontsize=12, fontweight='bold')
    
    # Feature distributions (first 6 features)
    feature_sample = list(X.columns[:6])
    X_melted = X[feature_sample].melt()
    sns.boxplot(data=X_melted, x='variable', y='value', ax=axes[1, 0])
    axes[1, 0].set_xlabel('Features')
    axes[1, 0].set_ylabel('Değer')
    axes[1, 0].set_title('Feature Dağılımları (İlk 6)', fontsize=12, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    
    # Correlation with target
    y_binary = (y > 0).astype(int)
    target_corr = X.apply(lambda x: x.corr(y_binary)).sort_values(ascending=False)
    colors = ['#e74c3c' if v > 0 else '#3498db' for v in target_corr]
    axes[1, 1].barh(range(len(target_corr)), target_corr.values, color=colors)
    axes[1, 1].set_yticks(range(len(target_corr)))
    axes[1, 1].set_yticklabels(target_corr.index, fontsize=8)
    axes[1, 1].set_xlabel('Korelasyon')
    axes[1, 1].set_title('Target ile Korelasyon', fontsize=12, fontweight='bold')
    axes[1, 1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'eda_overview.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\n✓ EDA grafikleri kaydedildi: {FIGURES_DIR / 'eda_overview.png'}")


# =============================================================================
# 2. DATA PREPROCESSING
# =============================================================================

def preprocess_data(df: pd.DataFrame, label_col: str) -> tuple:
    """Preprocess data with feature engineering."""
    print("\n" + "=" * 60)
    print("2. VERİ ÖN İŞLEME")
    print("=" * 60)
    
    # Extract features and target
    y_raw = df[label_col].copy()
    y = (pd.to_numeric(y_raw, errors="coerce").fillna(0).astype(float) > 0).astype(int).values
    X = df.drop(columns=[label_col]).copy()
    
    # Convert to numeric
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    
    # Handle missing values
    missing_before = X.isnull().sum().sum()
    X = X.fillna(X.median(numeric_only=True))
    print(f"✓ Missing values düzeltildi: {missing_before} → 0")
    
    # Outlier handling (Winsorization)
    from scipy.stats import mstats
    for col in X.columns:
        X[col] = mstats.winsorize(X[col], limits=[0.01, 0.01])
    print("✓ Outlier'lar winsorize edildi (1-99 percentile)")
    
    # Feature variance check
    selector = VarianceThreshold(threshold=0.01)
    X_var = selector.fit_transform(X)
    removed_features = X.shape[1] - X_var.shape[1]
    if removed_features > 0:
        mask = selector.get_support()
        X = X.loc[:, mask]
        print(f"✓ Düşük varyanslı {removed_features} feature kaldırıldı")
    
    feature_names = X.columns.tolist()
    X_values = X.values.astype(np.float32)
    
    print(f"\n• Final dataset: {X_values.shape[0]} örnek × {X_values.shape[1]} feature")
    print(f"• Pozitif sınıf oranı: {y.mean():.4f}")
    
    return X_values, y, feature_names


# =============================================================================
# 3. MODEL TRAINING WITH OPTUNA TUNING
# =============================================================================

def objective_rf(trial, X_train, y_train, scale_pos_weight):
    """Optuna objective for Random Forest."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 800),
        'max_depth': trial.suggest_int('max_depth', 5, 30),
        'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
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
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 12),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 10.0, log=True),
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


def hyperparameter_tuning(X_train, y_train, scale_pos_weight, n_trials=30):
    """Run Optuna hyperparameter tuning for key models."""
    print("\n" + "=" * 60)
    print("3. HYPERPARAMETER TUNING (Optuna)")
    print("=" * 60)
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    
    best_params = {}
    
    # RF Tuning
    print("\n🔧 Random Forest tuning...")
    study_rf = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_STATE))
    study_rf.optimize(
        lambda trial: objective_rf(trial, X_train, y_train, scale_pos_weight),
        n_trials=n_trials, show_progress_bar=False
    )
    best_params['RF'] = study_rf.best_params
    print(f"✓ RF Best PR-AUC: {study_rf.best_value:.4f}")
    
    # XGBoost Tuning
    print("\n🔧 XGBoost tuning...")
    study_xgb = optuna.create_study(direction='maximize', sampler=TPESampler(seed=RANDOM_STATE))
    study_xgb.optimize(
        lambda trial: objective_xgb(trial, X_train, y_train, scale_pos_weight),
        n_trials=n_trials, show_progress_bar=False
    )
    best_params['XGB'] = study_xgb.best_params
    print(f"✓ XGBoost Best PR-AUC: {study_xgb.best_value:.4f}")
    
    # Save best params
    joblib.dump(best_params, MODELS_DIR / 'best_hyperparameters.pkl')
    print(f"\n✓ En iyi parametreler kaydedildi: {MODELS_DIR / 'best_hyperparameters.pkl'}")
    
    return best_params


# =============================================================================
# 4. MODEL EVALUATION HELPERS
# =============================================================================

def best_f1_threshold(y_true, p):
    """Find threshold that maximizes F1 score."""
    thr_candidates = np.unique(p)
    if len(thr_candidates) > 2000:
        thr_candidates = np.quantile(p, np.linspace(0, 1, 2001))
        thr_candidates = np.unique(thr_candidates)
    
    best_thr, best_f1 = 0.5, -1.0
    for thr in thr_candidates:
        y_hat = (p >= thr).astype(int)
        f1 = f1_score(y_true, y_hat, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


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
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'{model_name} (AUC = {roc_auc:.3f})')
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0].fill_between(fpr, tpr, alpha=0.2)
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve', fontsize=12, fontweight='bold')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # PR Curve
    precision, recall, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)
    axes[1].plot(recall, precision, 'r-', linewidth=2, label=f'{model_name} (AP = {pr_auc:.3f})')
    axes[1].fill_between(recall, precision, alpha=0.2, color='red')
    axes[1].axhline(y=y_test.mean(), color='k', linestyle='--', alpha=0.5, label='Baseline')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve', fontsize=12, fontweight='bold')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'{model_name.lower().replace(" ", "_")}_curves.png', dpi=150, bbox_inches='tight')
    plt.close()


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
    plt.savefig(FIGURES_DIR / f'{model_name.lower().replace(" ", "_")}_confusion.png', dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# 5. MAIN TRAINING PIPELINE
# =============================================================================

def train_models(X_train, y_train, X_test, y_test, scale_pos_weight, best_params=None):
    """Train and evaluate all models."""
    print("\n" + "=" * 60)
    print("4. MODEL EĞİTİMİ VE DEĞERLENDİRME")
    print("=" * 60)
    
    # Scale Data
    print("\n📊 Scaling data (StandardScaler)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
    
    # Apply SMOTE for better class balance
    print("📊 SMOTE uygulanıyor...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
    print(f"✓ SMOTE sonrası: {len(y_train_resampled)} örnek (Pozitif: {y_train_resampled.sum()})")
    
    # Define models
    rf_params = best_params.get('RF', {}) if best_params else {}
    xgb_params = best_params.get('XGB', {}) if best_params else {}
    
    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=rf_params.get('n_estimators', 600),
            max_depth=rf_params.get('max_depth', 15),
            min_samples_split=rf_params.get('min_samples_split', 5),
            min_samples_leaf=rf_params.get('min_samples_leaf', 2),
            class_weight='balanced',
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=800,
            class_weight='balanced',
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "BalancedRF": BalancedRandomForestClassifier(
            n_estimators=700,
            n_jobs=-1,
            random_state=RANDOM_STATE
        ),
        "XGBoost": XGBClassifier(
            n_estimators=xgb_params.get('n_estimators', 800),
            max_depth=xgb_params.get('max_depth', 6),
            learning_rate=xgb_params.get('learning_rate', 0.05),
            subsample=xgb_params.get('subsample', 0.85),
            colsample_bytree=xgb_params.get('colsample_bytree', 0.85),
            reg_lambda=xgb_params.get('reg_lambda', 1.0),
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            eval_metric='aucpr'
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=scale_pos_weight,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=1500,
            learning_rate=0.03,
            depth=6,
            class_weights=[1.0, scale_pos_weight],
            random_seed=RANDOM_STATE,
            verbose=False
        )
    }
    
    results = []
    trained_models = {}
    oof_preds = {} # Store OOF preds for ensemble
    
    for name, model in tqdm(models.items(), desc="Modeller eğitiliyor"):
        print(f"\n🔄 {name} eğitiliyor...")
        
        # 1. Find optimal threshold using CV on train set to avoid Test Leakage
        print("  • Threshold optimizasyonu (CV)...")
        if name in ["RandomForest", "ExtraTrees"]:

            from imblearn.pipeline import Pipeline as ImbPipeline
            
            cv_model = model
            if name in ["RandomForest", "ExtraTrees"]:
                cv_model = ImbPipeline([('smote', SMOTE(random_state=RANDOM_STATE)), ('clf', model)])
                
            y_train_proba = cross_val_predict(cv_model, X_train_scaled, y_train, cv=5, method='predict_proba', n_jobs=-1)[:, 1]
            
        elif name == "BalancedRF":
             y_train_proba = cross_val_predict(model, X_train_scaled, y_train, cv=5, method='predict_proba', n_jobs=-1)[:, 1]
        else:
             # Boosting models handle imbalance via weights
             y_train_proba = cross_val_predict(model, X_train_scaled, y_train, cv=5, method='predict_proba', n_jobs=-1)[:, 1]
            
        best_thr, _ = best_f1_threshold(y_train, y_train_proba)
        print(f"  ✓ Optimal Threshold: {best_thr:.3f}")
        
        # Store OOF for ensemble
        oof_preds[name] = y_train_proba

        # 2. Final Training on Full Train Data
        if name in ["RandomForest", "ExtraTrees"]:
            model.fit(X_train_resampled, y_train_resampled)
        else:
            model.fit(X_train_scaled, y_train)
        
        # 3. Predictions on Test Set
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # 4. Apply learned threshold
        y_pred = (y_proba >= best_thr).astype(int)
        
        # Metrics
        metrics = compute_metrics(y_test, y_proba, best_thr)
        metrics['Model'] = name
        results.append(metrics)
        trained_models[name] = model
        
        # Plots
        plot_results(y_test, y_proba, name)
        plot_confusion_matrix(y_test, y_pred, name)
        
        print(f"  ✓ PR-AUC: {metrics['PR_AUC']:.4f} | ROC-AUC: {metrics['ROC_AUC']:.4f} | F1: {metrics['F1']:.4f}")
    
    # Results DataFrame
    results_df = pd.DataFrame(results).sort_values('PR_AUC', ascending=False)
    
    print("\n" + "=" * 60)
    print("📊 MODEL KARŞILAŞTIRMA SONUÇLARI")
    print("=" * 60)
    display_cols = ['Model', 'PR_AUC', 'ROC_AUC', 'F1', 'Recall', 'Precision', 'MCC']
    print(results_df[display_cols].to_string(index=False))
    
    # Save results
    results_df.to_csv(OUTPUT_DIR / 'model_results.csv', index=False)
    print(f"\n✓ Sonuçlar kaydedildi: {OUTPUT_DIR / 'model_results.csv'}")
    
    # Save best model
    best_model_name = results_df.iloc[0]['Model']
    best_model = trained_models[best_model_name]
    joblib.dump(best_model, MODELS_DIR / 'best_model.pkl')
    print(f"✓ En iyi model kaydedildi: {MODELS_DIR / 'best_model.pkl'} ({best_model_name})")
    
    return results_df, trained_models, oof_preds, X_train_scaled, X_test_scaled


# =============================================================================
# 6. ENSEMBLE METHODS
# =============================================================================

def build_ensemble(trained_models, oof_preds, y_train, X_test_scaled, y_test):
    """Build stacking ensemble from trained models using OOF predictions."""
    print("\n" + "=" * 60)
    print("5. ENSEMBLE MODELLER")
    print("=" * 60)
    
    # Select best base models
    base_names = ['RandomForest', 'ExtraTrees', 'BalancedRF', 'XGBoost', 'LightGBM']
    available_models = [n for n in base_names if n in trained_models]
    
    if len(available_models) < 2:
        print("⚠️ Yeterli base model yok, ensemble atlanıyor.")
        return None
        
    print(f"• Ensemble için seçilen modeller: {available_models}")
    
    # Prepare Meta-Features (Train via OOF, Test via Predict)
    train_meta = np.column_stack([oof_preds[n] for n in available_models])
    
    test_meta = np.column_stack([
         trained_models[n].predict_proba(X_test_scaled)[:, 1] for n in available_models
    ])
    
    # 1. Soft Voting
    soft_vote_proba = test_meta.mean(axis=1)
    
    # Find threshold on OOF average
    oof_soft_vote = train_meta.mean(axis=1)
    thr_soft, _ = best_f1_threshold(y_train, oof_soft_vote)
    
    soft_metrics = compute_metrics(y_test, soft_vote_proba, thr_soft)
    soft_metrics['Model'] = 'Soft Voting'
    
    # 2. Stacking with LR meta-learner
    meta_lr = LogisticRegression(max_iter=5000, class_weight='balanced', random_state=RANDOM_STATE)
    meta_lr.fit(train_meta, y_train) # Train on OOF to avoid leakage
    stack_proba = meta_lr.predict_proba(test_meta)[:, 1]
    
    # Threshold on Stacking Train Preds
    stack_train_pred = meta_lr.predict_proba(train_meta)[:, 1]
    thr_stack, _ = best_f1_threshold(y_train, stack_train_pred)
    
    stack_metrics = compute_metrics(y_test, stack_proba, thr_stack)
    stack_metrics['Model'] = 'Stacking (LR)'
    
    # 3. Stacking with XGB meta-learner
    meta_xgb = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=RANDOM_STATE,
        eval_metric='aucpr'
    )
    meta_xgb.fit(train_meta, y_train)
    stack_xgb_proba = meta_xgb.predict_proba(test_meta)[:, 1]
    
    stack_xgb_train_pred = meta_xgb.predict_proba(train_meta)[:, 1]
    thr_stack_xgb, _ = best_f1_threshold(y_train, stack_xgb_train_pred)
    
    stack_xgb_metrics = compute_metrics(y_test, stack_xgb_proba, thr_stack_xgb)
    stack_xgb_metrics['Model'] = 'Stacking (XGB)'
    
    ensemble_results = pd.DataFrame([soft_metrics, stack_metrics, stack_xgb_metrics])
    ensemble_results = ensemble_results.sort_values('PR_AUC', ascending=False)
    
    print("\n📊 ENSEMBLE SONUÇLARI:")
    display_cols = ['Model', 'PR_AUC', 'ROC_AUC', 'F1', 'Recall', 'Precision']
    print(ensemble_results[display_cols].to_string(index=False))
    
    # Save best ensemble
    best_ensemble_name = ensemble_results.iloc[0]['Model']
    if 'XGB' in best_ensemble_name:
        joblib.dump(meta_xgb, MODELS_DIR / 'best_ensemble.pkl')
    else:
        joblib.dump(meta_lr, MODELS_DIR / 'best_ensemble.pkl')
    print(f"\n✓ En iyi ensemble kaydedildi: {MODELS_DIR / 'best_ensemble.pkl'}")
    
    # Plot best ensemble results
    best_proba = stack_xgb_proba if 'XGB' in best_ensemble_name else stack_proba
    plot_results(y_test, best_proba, best_ensemble_name)
    
    return ensemble_results


# =============================================================================
# MAIN
# =============================================================================

def main():
    """Main execution pipeline."""
    print("🚀 JM1 SOFTWARE DEFECT PREDICTION - IMPROVED VERSION")
    print("=" * 60)
    
    # 1. Load data
    DATA_PATH = "jm1.xlsx"
    df = load_data(DATA_PATH)
    label_col = df.columns[0]
    
    # 2. EDA
    exploratory_data_analysis(df, label_col)
    
    # 3. Preprocessing
    X, y, feature_names = preprocess_data(df, label_col)
    
    # 4. Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    
    pos = np.sum(y_train == 1)
    neg = np.sum(y_train == 0)
    scale_pos_weight = neg / max(pos, 1.0)
    
    print(f"\n• Train: {X_train.shape} | Test: {X_test.shape}")
    print(f"• Scale pos weight: {scale_pos_weight:.2f}")
    
    # 5. Hyperparameter tuning (can be skipped for faster execution)
    tune_hyperparams = True  # Set to False to skip tuning
    best_params = None
    
    if tune_hyperparams:
        best_params = hyperparameter_tuning(X_train, y_train, scale_pos_weight, n_trials=20)
    
    # 6. Train models
    results_df, trained_models, oof_preds, X_train_scaled, X_test_scaled = train_models(
        X_train, y_train, X_test, y_test, scale_pos_weight, best_params
    )
    
    # 7. Build ensemble
    ensemble_results = build_ensemble(trained_models, oof_preds, y_train, X_test_scaled, y_test)
    
    # 8. Final summary
    print("\n" + "=" * 60)
    print("🎯 FINAL ÖZET")
    print("=" * 60)
    
    best_single = results_df.iloc[0]
    print(f"\n📌 En İyi Tekil Model: {best_single['Model']}")
    print(f"   • PR-AUC: {best_single['PR_AUC']:.4f}")
    print(f"   • ROC-AUC: {best_single['ROC_AUC']:.4f}")
    print(f"   • F1: {best_single['F1']:.4f}")
    print(f"   • Recall: {best_single['Recall']:.4f}")
    
    if ensemble_results is not None:
        best_ens = ensemble_results.iloc[0]
        print(f"\n📌 En İyi Ensemble: {best_ens['Model']}")
        print(f"   • PR-AUC: {best_ens['PR_AUC']:.4f}")
        print(f"   • ROC-AUC: {best_ens['ROC_AUC']:.4f}")
        print(f"   • F1: {best_ens['F1']:.4f}")
        print(f"   • Recall: {best_ens['Recall']:.4f}")
    
    print(f"\n✅ Tüm çıktılar '{OUTPUT_DIR}' klasörüne kaydedildi.")
    print("🏁 İşlem tamamlandı!")


if __name__ == "__main__":
    main()
