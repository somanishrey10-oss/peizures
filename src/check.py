import sys
sys.path.append('src')
from load import load_dog

DATA_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'

for dog in ['Dog_1', 'Dog_2']:
    segments = load_dog(DATA_DIR, dog=dog)
    preictal   = sum(1 for _, label, _ in segments if label == 1)
    interictal = sum(1 for _, label, _ in segments if label == 0)
    print(f'{dog} — Preictal: {preictal}, Interictal: {interictal}')