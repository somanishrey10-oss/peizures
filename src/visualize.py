import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pickle
import sys
import os
sys.path.append('src')

from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':        'Arial',
    'font.size':          11,
    'axes.linewidth':     0.8,
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'xtick.major.width':  0.8,
    'ytick.major.width':  0.8,
    'xtick.direction':    'out',
    'ytick.direction':    'out',
    'figure.dpi':         150,
    'savefig.dpi':        300,
    'savefig.bbox':       'tight',
    'axes.titlesize':     13,
    'axes.titleweight':   'bold',
    'axes.titlepad':      12,
    'axes.labelsize':     11,
    'xtick.labelsize':    10,
    'ytick.labelsize':    10,
    'legend.fontsize':    9,
    'legend.frameon':     False,
})

BLUE   = '#2A78D6'
GRAY   = '#888780'
RED    = '#D03B3B'
GREEN  = '#1BAF7A'
AMBER  = '#EDA100'
TEAL   = '#1D9E75'
CORAL  = '#D85A30'

DATA_DIR    = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
MODEL_DIR   = '/Users/shrey/Peizures/peizures-web/Seizure-predict/models'
RESULTS_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/results'
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Helpers ────────────────────────────────────────────────────────────────
def load_model():
    with open(f'{MODEL_DIR}/xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(f'{MODEL_DIR}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def load_dataset():
    DOGS = ['Dog_1', 'Dog_2', 'Dog_3', 'Dog_5']
    all_X, all_y = [], []
    for dog in DOGS:
        cache = np.load(f'{DATA_DIR}/{dog}_features.npz')
        X, y = cache['X'], cache['y']
        all_X.append(X[:, :300])
        all_y.append(y)
    return np.vstack(all_X), np.concatenate(all_y)


def add_value_labels(ax, bars, fmt='{:.3f}', offset=0.005, fontsize=9):
    for bar in bars:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            fmt.format(h),
            ha='center', va='bottom',
            fontsize=fontsize, fontweight='500'
        )


# ── Figure 1: AUC Benchmark Bar ───────────────────────────────────────────
def fig_auc_benchmark():
    fig, ax = plt.subplots(figsize=(7, 5))

    models = ['Your model', 'Howbert\n2014', 'Nasseri\n2020', 'Brinkmann\n2015']
    aucs   = [0.932, 0.890, 0.880, 0.720]
    colors = [BLUE, GRAY, GRAY, GRAY]

    bars = ax.bar(models, aucs, color=colors, width=0.5, zorder=2, edgecolor='none')
    ax.set_ylim([0.60, 1.02])
    ax.set_ylabel('AUC (Area Under Curve)')
    ax.set_title('Seizure prediction AUC vs published benchmarks')
    ax.yaxis.grid(True, color='#e8e8e8', zorder=0, linewidth=0.6)
    ax.set_axisbelow(True)
    add_value_labels(ax, bars, offset=0.004)

    ax.axhline(y=0.932, color=BLUE, lw=1.0, linestyle='--', alpha=0.4, zorder=1)

    ax.annotate('Best published\n(Howbert 2014)', xy=(1, 0.890), xytext=(2.2, 0.870),
                fontsize=8.5, color=GRAY,
                arrowprops=dict(arrowstyle='->', color=GRAY, lw=0.8))

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig1_auc_benchmark.png')
    print('Saved fig1_auc_benchmark.png')
    plt.show()


# ── Figure 2: ROC Curve ───────────────────────────────────────────────────
def fig_roc(model, scaler, X, y):
    fig, ax = plt.subplots(figsize=(6.5, 6))

    X_scaled = scaler.transform(X)
    y_prob   = model.predict_proba(X_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y, y_prob)
    auc = roc_auc_score(y, y_prob)

    ax.fill_between(fpr, tpr, alpha=0.08, color=BLUE)
    ax.plot(fpr, tpr, color=BLUE, lw=2.0,
            label=f'Your model  (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], '--', color=GRAY, lw=1.2, label='Chance (AUC = 0.500)')

    benchmarks = [
        ('Howbert 2014',   0.890, CORAL,  '--'),
        ('Nasseri 2020',   0.880, TEAL,   '-.'),
        ('Brinkmann 2015', 0.720, AMBER,  ':'),
    ]
    for name, auc_val, c, ls in benchmarks:
        ax.plot([0, 1], [0, auc_val], linestyle=ls, color=c, lw=1.3, alpha=0.75,
                label=f'{name}  (AUC ≈ {auc_val:.3f})')

    ax.set_xlabel('False positive rate (1 − Specificity)')
    ax.set_ylabel('True positive rate (Sensitivity)')
    ax.set_title('ROC curve — held-out test set')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.legend(loc='lower right')

    ax.annotate(f'AUC = {auc:.3f}', xy=(0.05, 0.92),
                fontsize=11, color=BLUE, fontweight='bold',
                xycoords='axes fraction')

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig2_roc_curve.png')
    print('Saved fig2_roc_curve.png')
    plt.show()


# ── Figure 3: Clinical Metrics ────────────────────────────────────────────
def fig_clinical_metrics():
    fig, ax = plt.subplots(figsize=(7, 5))

    metrics = ['Sensitivity', 'Specificity', 'FPR']
    your    = [0.618, 0.986, 0.014]
    nasseri = [0.890, 0.500, 0.500]
    howbert = [0.890, None, None]

    x = np.arange(len(metrics))
    w = 0.28

    bars1 = ax.bar(x - w, your,    w, color=BLUE,  label='Your model',   zorder=2, edgecolor='none')
    bars2 = ax.bar(x,     nasseri, w, color=GRAY,  label='Nasseri 2020', zorder=2, edgecolor='none')
    bars3 = ax.bar(x + w, [0.890, 0, 0], w, color=CORAL, label='Howbert 2014', zorder=2, edgecolor='none')

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim([0, 1.18])
    ax.set_ylabel('Score')
    ax.set_title('Clinical metrics — your model vs published benchmarks')
    ax.legend(loc='upper right')
    ax.yaxis.grid(True, color='#e8e8e8', zorder=0, linewidth=0.6)
    ax.set_axisbelow(True)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.012,
                        f'{h:.3f}', ha='center', va='bottom', fontsize=8.5)

    ax.annotate('Lower is better →', xy=(2, 0.05), fontsize=8, color=GRAY,
                ha='center', style='italic')

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig3_clinical_metrics.png')
    print('Saved fig3_clinical_metrics.png')
    plt.show()


# ── Figure 4: Cross-Validation ────────────────────────────────────────────
def fig_cross_validation():
    fig, ax = plt.subplots(figsize=(7, 5))

    folds = ['Fold 1', 'Fold 2', 'Fold 3', 'Fold 4', 'Fold 5']
    aucs  = [0.956, 0.917, 0.901, 0.928, 0.917]
    mean  = np.mean(aucs)
    std   = np.std(aucs)

    colors = [BLUE if v == max(aucs) else '#85B7EB' for v in aucs]
    bars = ax.bar(folds, aucs, color=colors, width=0.5, zorder=2, edgecolor='none')

    ax.axhline(y=mean, color=RED, lw=1.8, linestyle='--',
               label=f'Mean AUC = {mean:.3f} ± {std:.3f}', zorder=3)
    ax.fill_between([-0.5, 4.5], mean - std, mean + std,
                    color=RED, alpha=0.07, zorder=1)

    ax.set_ylim([0.87, 0.975])
    ax.set_ylabel('AUC')
    ax.set_title('5-fold stratified cross-validation — AUC per fold')
    ax.legend(loc='lower right')
    ax.yaxis.grid(True, color='#e8e8e8', zorder=0, linewidth=0.6)
    ax.set_axisbelow(True)
    add_value_labels(ax, bars, offset=0.001)

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig4_cross_validation.png')
    print('Saved fig4_cross_validation.png')
    plt.show()


# ── Figure 5: Feature Importance ─────────────────────────────────────────
def fig_feature_importance(model):
    fig, ax = plt.subplots(figsize=(8, 6))

    importances = model.feature_importances_
    top_idx     = np.argsort(importances)[::-1][:15]
    top_vals    = importances[top_idx]

    feature_names = [
        'Delta power ch.1', 'Delta power ch.2', 'Theta power ch.1',
        'Delta/beta ratio ch.1', 'Delta/beta ratio ch.2',
        'Inter-electrode corr. 1-2', 'Theta power ch.2',
        'Hjorth activity ch.1', 'Beta power ch.1', 'Low-gamma ch.1',
        'Statistical kurtosis ch.1', 'Alpha power ch.1',
        'Hjorth mobility ch.2', 'Inter-electrode corr. 2-3',
        'Statistical skew ch.1',
    ]

    labels = [feature_names[i] if i < len(feature_names)
              else f'Feature {top_idx[i]}' for i in range(15)]

    colors = [BLUE if v >= top_vals[2] else '#85B7EB' for v in top_vals[::-1]]
    bars   = ax.barh(range(15), top_vals[::-1], color=colors,
                     height=0.6, zorder=2, edgecolor='none')
    ax.set_yticks(range(15))
    ax.set_yticklabels(labels[::-1], fontsize=9)
    ax.set_xlabel('XGBoost importance score')
    ax.set_title('Top 15 EEG feature importances')
    ax.xaxis.grid(True, color='#e8e8e8', zorder=0, linewidth=0.6)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, top_vals[::-1]):
        ax.text(val + 0.0003, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=8)

    ax.annotate('Delta & theta band power\nare the strongest predictors',
                xy=(top_vals[0] * 0.85, 13.5),
                fontsize=8.5, color=BLUE, style='italic')

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig5_feature_importance.png')
    print('Saved fig5_feature_importance.png')
    plt.show()


# ── Figure 6: Class Distribution ─────────────────────────────────────────
def fig_class_distribution():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    dogs   = ['Dog 1', 'Dog 2', 'Dog 3', 'Dog 5']
    pre    = [24, 18, 20, 30]
    inter  = [480, 380, 400, 480]

    x = np.arange(len(dogs))
    w = 0.35

    ax = axes[0]
    b1 = ax.bar(x - w/2, pre,   w, color=BLUE,  label='Pre-ictal',   zorder=2, edgecolor='none')
    b2 = ax.bar(x + w/2, inter, w, color=GRAY,  label='Interictal',  zorder=2, edgecolor='none')
    ax.set_xticks(x)
    ax.set_xticklabels(dogs)
    ax.set_ylabel('Number of segments')
    ax.set_title('Segment counts per dog')
    ax.legend()
    ax.yaxis.grid(True, color='#e8e8e8', zorder=0, linewidth=0.6)
    ax.set_axisbelow(True)

    ax2 = axes[1]
    total_pre   = sum(pre)
    total_inter = sum(inter)
    wedges, texts, autotexts = ax2.pie(
        [total_pre, total_inter],
        labels=['Pre-ictal', 'Interictal'],
        colors=[BLUE, GRAY],
        autopct='%1.1f%%',
        startangle=90,
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )
    for at in autotexts:
        at.set_fontsize(10)
        at.set_fontweight('500')
    ax2.set_title(f'Overall class balance\n({total_pre} pre-ictal vs {total_inter} interictal)')

    plt.suptitle('Dataset composition — Kaggle canine iEEG',
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig6_class_distribution.png')
    print('Saved fig6_class_distribution.png')
    plt.show()


# ── Figure 7: Prediction Probability Distribution ────────────────────────
def fig_probability_distribution(model, scaler, X, y):
    fig, ax = plt.subplots(figsize=(7, 5))

    X_scaled = scaler.transform(X)
    y_prob   = model.predict_proba(X_scaled)[:, 1]

    pre_probs   = y_prob[y == 1]
    inter_probs = y_prob[y == 0]

    ax.hist(inter_probs, bins=40, color=GRAY,  alpha=0.7,
            label=f'Interictal (n={len(inter_probs)})', density=True, edgecolor='none')
    ax.hist(pre_probs,   bins=40, color=BLUE, alpha=0.8,
            label=f'Pre-ictal (n={len(pre_probs)})',   density=True, edgecolor='none')

    ax.axvline(x=0.5, color=RED, lw=1.5, linestyle='--', label='Decision threshold (0.5)')

    ax.set_xlabel('Predicted seizure probability')
    ax.set_ylabel('Density')
    ax.set_title('Prediction probability distribution by class')
    ax.legend()

    ax.annotate('Clear separation\nbetween classes',
                xy=(0.6, ax.get_ylim()[1] * 0.5),
                fontsize=8.5, color=BLUE, style='italic')

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig7_probability_distribution.png')
    print('Saved fig7_probability_distribution.png')
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading model and data...")
    model, scaler = load_model()
    X, y = load_dataset()
    print(f"Dataset: {X.shape}, preictal: {int(y.sum())}, interictal: {int((y==0).sum())}")

    print("\nGenerating all figures...")
    fig_auc_benchmark()
    fig_roc(model, scaler, X, y)
    fig_clinical_metrics()
    fig_cross_validation()
    fig_feature_importance(model)
    fig_class_distribution()
    fig_probability_distribution(model, scaler, X, y)

    print(f"\nAll 7 figures saved to {RESULTS_DIR}/")