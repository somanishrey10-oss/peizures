import os
import numpy as np
from scipy.io import loadmat

def load_segment(filepath):
    """
    Load a single .mat segment file.
    Returns: (data, label, sampling_rate)
      data: numpy array of shape (n_channels, n_samples)
      label: 1 = preictal, 0 = interictal
      sampling_rate: Hz
    """
    mat = loadmat(filepath)
    
    # The .mat files store data under a struct — find it
    struct_key = [k for k in mat.keys() if not k.startswith('_')][0]
    struct = mat[struct_key]
    
    data = struct['data'][0, 0]
    sampling_rate = int(struct['sampling_frequency'][0, 0][0, 0])
    
    # Label from filename
    filename = os.path.basename(filepath)
    if 'preictal' in filename:
        label = 1
    elif 'interictal' in filename:
        label = 0
    else:
        label = -1  # test segment, unknown
    
    return data, label, sampling_rate


def load_dog(data_dir, dog='Dog_1'):
    """
    Load all segments for one dog.
    Returns: list of (data, label, sampling_rate) tuples
    """
    dog_dir = os.path.join(data_dir, dog)
    segments = []
    
    files = sorted([f for f in os.listdir(dog_dir) if f.endswith('.mat')])
    
    print(f"Found {len(files)} files for {dog}")
    
    for fname in files:
        if 'test' in fname:
            continue  # skip test segments for now
        fpath = os.path.join(dog_dir, fname)
        try:
            data, label, sr = load_segment(fpath)
            segments.append((data, label, sr))
            print(f"  Loaded {fname} | shape: {data.shape} | label: {label} | sr: {sr}Hz")
        except Exception as e:
            print(f"  FAILED {fname}: {e}")
    
    return segments


if __name__ == '__main__':
    DATA_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
    segments = load_dog(DATA_DIR, dog='Dog_1')
    
    print(f"\nTotal segments loaded: {len(segments)}")
    preictal = sum(1 for _, label, _ in segments if label == 1)
    interictal = sum(1 for _, label, _ in segments if label == 0)
    print(f"  Preictal:   {preictal}")
    print(f"  Interictal: {interictal}")