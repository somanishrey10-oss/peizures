import numpy as np
import pickle
import sys
sys.path.append('src')

from preprocess import preprocess_segment
from features import extract_features

def load_model(model_dir):
    with open(f'{model_dir}/xgb_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open(f'{model_dir}/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler


def predict_segment(data, sr, model, scaler, feature_size=300):
    """
    Takes a raw EEG segment and returns seizure probability.
    data: (n_channels, n_samples)
    sr: sampling rate in Hz
    Returns: probability between 0 and 1
    """
    cleaned  = preprocess_segment(data, fs=sr)
    features = extract_features(cleaned, fs=sr)
    
    # Trim to match training feature size
    features = features[:feature_size]
    features = features.reshape(1, -1)
    features_scaled = scaler.transform(features)
    
    prob = model.predict_proba(features_scaled)[0, 1]
    return prob


def interpret(prob, threshold=0.5):
    """
    Convert probability to human-readable alert.
    """
    if prob >= 0.8:
        return f"🔴 HIGH RISK — Seizure likely within 90 minutes (p={prob:.2f})"
    elif prob >= threshold:
        return f"🟡 ELEVATED — Seizure possible, monitor closely (p={prob:.2f})"
    else:
        return f"🟢 NORMAL — No seizure predicted (p={prob:.2f})"


def run_on_file(filepath, model_dir):
    """
    Run prediction on a single .mat file.
    Used for testing on known segments.
    """
    from scipy.io import loadmat
    import os

    model, scaler = load_model(model_dir)

    mat = loadmat(filepath)
    struct_key = [k for k in mat.keys() if not k.startswith('_')][0]
    struct = mat[struct_key]
    data = struct['data'][0, 0]
    sr   = int(struct['sampling_frequency'][0, 0][0, 0])

    prob = predict_segment(data, sr, model, scaler)
    label = 'preictal' if 'preictal' in os.path.basename(filepath) else 'interictal'

    print(f"File:        {os.path.basename(filepath)}")
    print(f"True label:  {label}")
    print(f"Probability: {prob:.4f}")
    print(f"Prediction:  {interpret(prob)}")
    return prob


if __name__ == '__main__':
    import os

    MODEL_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/models'
    DATA_DIR  = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'

    model, scaler = load_model(MODEL_DIR)

    # Test on a known preictal segment
    print("=== Testing on PREICTAL segment ===")
    preictal_file = f'{DATA_DIR}/Dog_1/Dog_1_preictal_segment_0001.mat'
    run_on_file(preictal_file, MODEL_DIR)

    print()

    # Test on a known interictal segment
    print("=== Testing on INTERICTAL segment ===")
    interictal_file = f'{DATA_DIR}/Dog_1/Dog_1_interictal_segment_0001.mat'
    run_on_file(interictal_file, MODEL_DIR)