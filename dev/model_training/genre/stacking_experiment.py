"""Stage-2 stacking: logistic regression on the 13 OOF class scores (+ BPM) per class, artist-grouped CV. Compares AP against the plain LR+HGB mean."""

import _bootstrap
import gzip, json, pickle, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score as ap
from lib.genre.classes import PLAYLIST_COUNTS, apply_label_overrides

warnings.filterwarnings("ignore")
GT = "debug/genre_training/"
feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats]
classes = [c for c, n in PLAYLIST_COUNTS.items() if n >= 10]
Y = np.array([[c in t["genres"] for c in classes] for t in labels])
groups = np.array([(t["artist"] or t["id"]).lower() for t in labels])
P = (np.load(GT + "oof_lr_all.npy") + np.load(GT + "oof_hgb_all.npy")) / 2
Z = np.log((P + 1e-3) / (1 - P + 1e-3))
S = np.zeros(P.shape)
for j, c in enumerate(classes):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=7).split(Z, Y[:, j], groups):
        S[te, j] = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000).fit(Z[tr], Y[tr, j]).predict_proba(Z[te])[:, 1]
    print("%-18s mean %.3f  stacked %.3f" % (c, ap(Y[:, j], P[:, j]), ap(Y[:, j], S[:, j])))
