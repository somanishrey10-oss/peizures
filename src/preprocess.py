import numpy as np
from scipy.signal import butter, filtfilt, iirnotch

def bandpass_filter(data, lowcut=0.5, highcut=70.0, fs=400, order=4):
    """
    Bandpass filter: keep only 0.5–70 Hz (removes DC drift and high-freq noise)
    data: (n_channels, n_samples)
    """
    nyq = fs / 2.0
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    filtered = np.array([filtfilt(b, a, channel) for channel in data])
    return filtered


def notch_filter(data, freq=60.0, fs=400, quality=30):
    """
    Notch filter: remove 60 Hz power line noise
    """
    b, a = iirnotch(freq, quality, fs)
    filtered = np.array([filtfilt(b, a, channel) for channel in data])
    return filtered


def normalize(data):
    """
    Z-score normalize each channel independently
    """
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True)
    std[std == 0] = 1  # avoid divide by zero
    return (data - mean) / std


def clip_artifacts(data, threshold=5.0):
    """
    Clip extreme values — anything beyond threshold standard deviations
    is likely a movement artifact
    """
    return np.clip(data, -threshold, threshold)


def preprocess_segment(data, fs=400):
    """
    Full preprocessing pipeline for one segment.
    data: (n_channels, n_samples)
    Returns: cleaned data, same shape
    """
    data = bandpass_filter(data, fs=fs)
    data = notch_filter(data, fs=fs)
    data = normalize(data)
    data = clip_artifacts(data)
    return data


if __name__ == '__main__':
    # Test on Dog_1
    import sys
    sys.path.append('.')
    from load import load_dog

    DATA_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
    segments = load_dog(DATA_DIR, dog='Dog_1')

    # Test on first segment
    data, label, sr = segments[0]
    print(f"Before preprocessing: mean={data.mean():.4f}, std={data.std():.4f}, shape={data.shape}")

    cleaned = preprocess_segment(data, fs=sr)
    print(f"After preprocessing:  mean={cleaned.mean():.4f}, std={cleaned.std():.4f}, shape={cleaned.shape}")
    print("Preprocessing working correctly" if cleaned.shape == data.shape else "ERROR: shape mismatch")