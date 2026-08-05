import pickle, numpy as np, sys
sys.path.append('src')
from load import load_dog
from preprocess import preprocess_segment
from features import extract_features
from sklearn.metrics import roc_auc_score, confusion_matrix

DATA_DIR  = '/Users/shrey/Peizures/peizures-web/Seizure-predict/data'
MODEL_DIR = '/Users/shrey/Peizures/peizures-web/Seizure-predict/models'

with open(f'{MODEL_DIR}/xgb_model.pkl','rb') as f: model = pickle.load(f)
with open(f'{MODEL_DIR}/scaler.pkl','rb') as f: scaler = pickle.load(f)

segments = load_dog(DATA_DIR, dog='Dog_1')
X, y = [], []
for data, label, sr in segments:
    if label == -1: continue
    X.append(extract_features(preprocess_segment(data, fs=sr), fs=sr))
    y.append(label)

X, y = np.array(X), np.array(y)
y_prob = model.predict_proba(scaler.transform(X))[:,1]
y_pred = (y_prob >= 0.5).astype(int)
tn,fp,fn,tp = confusion_matrix(y, y_pred).ravel()

print(f'Sensitivity: {tp/(tp+fn):.3f}')
print(f'Specificity: {tn/(tn+fp):.3f}')
print(f'FPR:         {fp/(fp+tn):.3f}')
print(f'AUC:         {roc_auc_score(y, y_prob):.3f}')