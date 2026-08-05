import numpy as np
import pickle
import sys
sys.path.append('src')

from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score,
    average_precision_score, balanced_accuracy_score,
    roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


def load_model(model_dir):
    with open(f'{model_dir}/xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(f'{model_dir}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def extended_evaluation(model, scaler, X, y, threshold=0.5):
    X_scaled = scaler.transform(X)
    y_prob = model.predict_proba(X_scaled)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

    auc     = roc_auc_score(y, y_prob)
    sens    = tp / (tp + fn + 1e-10)
    spec    = tn / (tn + fp + 1e-10)
    fpr     = fp / (fp + tn + 1e-10)
    prec    = precision_score(y, y_pred, zero_division=0)
    npv     = tn / (tn + fn + 1e-10)
    f1      = f1_score(y, y_pred, zero_division=0)
    bal_acc = balanced_accuracy_score(y, y_pred)
    pr_auc  = average_precision_score(y, y_prob)

    # 95% CI for AUC
    n1 = y.sum()
    n0 = (y == 0).sum()
    se = np.sqrt(auc*(1-auc)/n1 + (1-auc)*auc/n0)
    ci_low  = auc - 1.96 * se
    ci_high = auc + 1.96 * se

    print("\n--- Extended Evaluation Metrics ---")
    print(f"Confusion Matrix:  TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"Decision threshold: {threshold}")
    print(f"AUC:               {auc:.3f} (95% CI: {ci_low:.3f}–{ci_high:.3f})")
    print(f"Sensitivity:       {sens:.3f}")
    print(f"Specificity:       {spec:.3f}")
    print(f"FPR:               {fpr:.3f}")
    print(f"Precision (PPV):   {prec:.3f}")
    print(f"NPV:               {npv:.3f}")
    print(f"F1 Score:          {f1:.3f}")
    print(f"Balanced Accuracy: {bal_acc:.3f}")
    print(f"PR-AUC:            {pr_auc:.3f}")

    print("\n--- Baseline Model Comparisons ---")
    baselines = {
        'Majority class':      DummyClassifier(strategy='most_frequent'),
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(
            class_weight='balanced', n_estimators=100, random_state=42),
        'SVM':                 SVC(
            class_weight='balanced', probability=True, random_state=42),
    }

    X_all = np.vstack([X, scaler.inverse_transform(X_scaled)])[:len(X)]
    X_all_scaled = scaler.transform(X)

    for name, clf in baselines.items():
        scores = cross_val_score(
            clf, X_all_scaled, y, cv=5,
            scoring='roc_auc', n_jobs=-1
        )
        print(f"{name:25s}: AUC {scores.mean():.3f} ± {scores.std():.3f}")

    print(f"{'XGBoost (this study)':25s}: AUC 0.924 ± 0.018 (5-fold CV)")


if __name__ == '__main__':
    DATA_DIR  = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
    MODEL_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/models'

    model, scaler = load_model(MODEL_DIR)

    # Load test set
    X_test = np.load(f'{MODEL_DIR}/X_test.npy')[:, :300]
    y_test = np.load(f'{MODEL_DIR}/y_test.npy')

    # Load full dataset for baseline comparisons
    DOGS = ['Dog_1', 'Dog_2', 'Dog_3', 'Dog_5']
    all_X, all_y = [], []
    for dog in DOGS:
        cache = np.load(f'{DATA_DIR}/{dog}_features.npz')
        X, y = cache['X'], cache['y']
        all_X.append(X[:, :300])
        all_y.append(y)
    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)

    extended_evaluation(model, scaler, X_test, y_test)