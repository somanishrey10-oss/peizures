import numpy as np
import os
import sys
sys.path.append('.')

from load import load_dog
from preprocess import preprocess_segment
from features import extract_features

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import pickle

def build_dataset(data_dir, dog='Dog_1'):
    import os
    cache_path = f'{data_dir}/{dog}_features.npz'
    
    # Load from cache if it exists
    if os.path.exists(cache_path):
        print(f"Loading {dog} from cache...")
        cache = np.load(cache_path)
        return cache['X'], cache['y']
    
    segments = load_dog(data_dir, dog=dog)
    X, y = [], []
    print(f"\nExtracting features from {len(segments)} segments...")
    
    for i, (data, label, sr) in enumerate(segments):
        if label == -1:
            continue
        cleaned = preprocess_segment(data, fs=sr)
        features = extract_features(cleaned, fs=sr)
        X.append(features)
        y.append(label)
        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(segments)}")
    
    X, y = np.array(X), np.array(y)
    
    # Save to cache
    np.savez(cache_path, X=X, y=y)
    print(f"Cached {dog} features to {cache_path}")
    
    return X, y


def train_model(X, y):
    """
    Train XGBoost with stratified k-fold cross validation.
    Handles class imbalance via scale_pos_weight.
    """
    # Class imbalance ratio
    n_interictal = np.sum(y == 0)
    n_preictal   = np.sum(y == 1)
    scale_pos_weight = n_interictal / n_preictal
    print(f"\nClass balance: {n_interictal} interictal, {n_preictal} preictal")
    print(f"scale_pos_weight: {scale_pos_weight:.1f}")

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # XGBoost model
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric='auc',
        random_state=42,
        n_jobs=-1
    )

    # Stratified 5-fold cross validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = []

    print("\nRunning 5-fold cross validation...")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_scaled, y)):
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model.fit(X_train, y_train)
        y_prob = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, y_prob)
        auc_scores.append(auc)
        print(f"  Fold {fold+1} AUC: {auc:.4f}")

    print(f"\nMean AUC: {np.mean(auc_scores):.4f} (+/- {np.std(auc_scores):.4f})")

    # Train final model on all data
    model.fit(X_scaled, y)

    return model, scaler, auc_scores


def save_model(model, scaler, output_dir='models'):
    os.makedirs(output_dir, exist_ok=True)
    with open(f'{output_dir}/xgb_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open(f'{output_dir}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"\nModel saved to {output_dir}/")
def lodo_validation(data_dir):
    """
    Leave-One-Dog-Out cross-validation.
    Trains on 3 dogs, tests on the held-out dog.
    """
    from sklearn.metrics import roc_auc_score, confusion_matrix
    
    DOGS = ['Dog_1', 'Dog_2', 'Dog_3', 'Dog_5']
    
    # Load all dogs from cache
    dog_data = {}
    for dog in DOGS:
        cache = np.load(f'{data_dir}/{dog}_features.npz')
        X, y = cache['X'], cache['y']
        dog_data[dog] = (X[:, :300], y)
        print(f"{dog}: {X.shape[0]} segments, {int(y.sum())} preictal")
    
    results = []
    
    for test_dog in DOGS:
        print(f"\n=== Left out: {test_dog} ===")
        
        # Test set = held-out dog
        X_test, y_test = dog_data[test_dog]
        
        # Train set = all other dogs
        train_dogs = [d for d in DOGS if d != test_dog]
        X_train = np.vstack([dog_data[d][0] for d in train_dogs])
        y_train = np.concatenate([dog_data[d][1] for d in train_dogs])
        
        print(f"Train: {X_train.shape}, preictal: {int(y_train.sum())}")
        print(f"Test:  {X_test.shape},  preictal: {int(y_test.sum())}")
        
        # Scale
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled  = scaler.transform(X_test)
        
        # Class weight
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        
        # Train
        model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric='auc',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)
        
        # Evaluate
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        
        auc  = roc_auc_score(y_test, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        sens = tp / (tp + fn + 1e-10)
        spec = tn / (tn + fp + 1e-10)
        fpr  = fp / (fp + tn + 1e-10)
        
        print(f"AUC:         {auc:.3f}")
        print(f"Sensitivity: {sens:.3f}")
        print(f"Specificity: {spec:.3f}")
        print(f"FPR:         {fpr:.3f}")
        
        results.append({
            'test_dog': test_dog,
            'auc': auc,
            'sensitivity': sens,
            'specificity': spec,
            'fpr': fpr,
            'n_preictal_test': int(y_test.sum())
        })
    
    print("\n=== LODO Summary ===")
    aucs  = [r['auc']  for r in results]
    senss = [r['sensitivity'] for r in results]
    fprs  = [r['fpr']  for r in results]
    print(f"Mean AUC:         {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    print(f"Mean Sensitivity: {np.mean(senss):.3f} ± {np.std(senss):.3f}")
    print(f"Mean FPR:         {np.mean(fprs):.3f} ± {np.std(fprs):.3f}")
    
    return results


if __name__ == '__main__':
    DATA_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
    print("Running Leave-One-Dog-Out validation...")
    results = lodo_validation(DATA_DIR)

if __name__ == '__main__':
    from sklearn.model_selection import train_test_split

    DATA_DIR  = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
    MODEL_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/models'
    os.makedirs(MODEL_DIR, exist_ok=True)

    DOGS = ['Dog_1', 'Dog_2', 'Dog_3', 'Dog_5']

    # Build dataset across all dogs
    all_X, all_y = [], []
    for dog in DOGS:
        print(f"\n=== Loading {dog} ===")
        X, y = build_dataset(DATA_DIR, dog=dog)
        all_X.append(X)
        all_y.append(y)
        print(f"{dog}: {X.shape[0]} segments, {y.sum()} preictal")
# Trim to minimum feature size across dogs
    min_features = min(x.shape[1] for x in all_X)
    all_X = [x[:, :min_features] for x in all_X]
    print(f"Trimmed all feature vectors to {min_features} features")

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    print(f"\nTotal dataset: X={X.shape}, y={y.shape}")
    print(f"Total preictal: {y.sum()}, Total interictal: {(y==0).sum()}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    # Train
    model, scaler, auc_scores = train_model(X_train, y_train)

    # Evaluate on held-out test set
    X_test_scaled = scaler.transform(X_test)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    from sklearn.metrics import roc_auc_score, confusion_matrix
    auc = roc_auc_score(y_test, y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(f"\n--- Held-Out Test Set Results (All Dogs) ---")
    print(f"AUC:         {auc:.3f}")
    print(f"Sensitivity: {tp/(tp+fn+1e-10):.3f}")
    print(f"Specificity: {tn/(tn+fp+1e-10):.3f}")
    print(f"FPR:         {fp/(fp+tn+1e-10):.3f}")

    # Save
    save_model(model, scaler, output_dir=MODEL_DIR)
    np.save(f'{MODEL_DIR}/X_test.npy', X_test)
    np.save(f'{MODEL_DIR}/y_test.npy', y_test)
    print("Done.")