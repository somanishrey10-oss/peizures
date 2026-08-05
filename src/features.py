import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from itertools import combinations

# Frequency band definitions (from your research brief)
BANDS = {
    'delta':     (0.5, 4),
    'theta':     (4, 8),
    'alpha':     (8, 13),
    'beta':      (13, 30),
    'low_gamma': (30, 70),
}

def power_in_band(data, fs=400):
    """
    Compute power in each frequency band for each channel.
    Returns: (n_channels * n_bands,) feature vector
    """
    features = []
    for channel in data:
        freqs, psd = welch(channel, fs=fs, nperseg=fs*2)
        for band, (low, high) in BANDS.items():
            idx = np.where((freqs >= low) & (freqs <= high))[0]
            power = np.trapz(psd[idx], freqs[idx])
            features.append(np.log1p(power))  # log scale
    return np.array(features)


def delta_beta_ratio(data, fs=400):
    """
    Delta/beta ratio — tracks sleep/wake state (Nasseri 2020)
    Returns: (n_channels,) feature vector
    """
    features = []
    for channel in data:
        freqs, psd = welch(channel, fs=fs, nperseg=fs*2)
        
        delta_idx = np.where((freqs >= 0.5) & (freqs <= 4))[0]
        beta_idx  = np.where((freqs >= 13) & (freqs <= 30))[0]
        
        delta_power = np.trapz(psd[delta_idx], freqs[delta_idx])
        beta_power  = np.trapz(psd[beta_idx],  freqs[beta_idx])
        
        ratio = delta_power / (beta_power + 1e-10)
        features.append(np.log1p(ratio))
    return np.array(features)


def inter_electrode_correlation(data):
    """
    Pairwise correlation between all channel pairs.
    Bilateral synchrony is the strongest pre-ictal feature (Brinkmann 2015)
    Returns: (n_pairs,) feature vector
    """
    n_channels = data.shape[0]
    features = []
    for i, j in combinations(range(n_channels), 2):
        corr = np.corrcoef(data[i], data[j])[0, 1]
        features.append(corr if not np.isnan(corr) else 0.0)
    return np.array(features)


def hjorth_parameters(data):
    """
    Hjorth activity, mobility, complexity per channel.
    Classic EEG features sensitive to seizure state changes.
    Returns: (n_channels * 3,) feature vector
    """
    features = []
    for channel in data:
        activity   = np.var(channel)
        d1         = np.diff(channel)
        mobility   = np.sqrt(np.var(d1) / (activity + 1e-10))
        d2         = np.diff(d1)
        complexity = np.sqrt(np.var(d2) / (np.var(d1) + 1e-10)) / (mobility + 1e-10)
        features.extend([activity, mobility, complexity])
    return np.array(features)


def statistical_features(data):
    """
    Mean, variance, skewness, kurtosis per channel.
    Returns: (n_channels * 4,) feature vector
    """
    features = []
    for channel in data:
        features.extend([
            np.mean(channel),
            np.var(channel),
            skew(channel),
            kurtosis(channel)
        ])
    return np.array(features)


def extract_features(data, fs=400):
    """
    Full feature extraction pipeline for one segment.
    Concatenates all feature groups into one vector.
    """
    f1 = power_in_band(data, fs)
    f2 = delta_beta_ratio(data, fs)
    f3 = inter_electrode_correlation(data)
    f4 = hjorth_parameters(data)
    f5 = statistical_features(data)

    feature_vector = np.concatenate([f1, f2, f3, f4, f5])
    return feature_vector


if __name__ == '__main__':
    import sys
    sys.path.append('.')
    from load import load_dog
    from preprocess import preprocess_segment

    DATA_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
    segments = load_dog(DATA_DIR, dog='Dog_1')

    # Test on first 3 segments
    for i in range(3):
        data, label, sr = segments[i]
        cleaned = preprocess_segment(data, fs=sr)
        features = extract_features(cleaned, fs=sr)
        print(f"Segment {i+1} | label: {label} | features shape: {features.shape} | any NaN: {np.isnan(features).any()}")

    print(f"\nFeature vector length: {features.shape[0]}")