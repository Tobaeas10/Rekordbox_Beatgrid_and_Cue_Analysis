"""T8b: does adding MERT embeddings (PCA 64, fit inside each fold) improve the OOF AP? Needs debug/genre_training/genre_embeddings.npz from extract_genre_embeddings.py.
Compares LR on hand features (185) vs LR on hand features + PCA(embeddings). Quick (LR only)."""

import _bootstrap
import gzip, json, pickle, warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from lib.genre.classes import PLAYLIST_COUNTS, apply_label_overrides

warnings.filterwarnings("ignore")
GT = "debug/genre_training/"
feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
emb = np.load(GT + "genre_embeddings.npz")
emb_by_id = dict(zip(emb["ids"].tolist(), emb["X"]))
labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats and t["id"] in emb_by_id]
names = [k for k, v in next(iter(feats.values())).items() if k != "versions" and isinstance(v, (int, float))]
X = np.array([[feats[t["id"]].get(n, np.nan) for n in names] for t in labels], float)
X[~np.isfinite(X)] = np.nan
E = np.array([emb_by_id[t["id"]] for t in labels])
classes = [c for c, n in PLAYLIST_COUNTS.items() if n >= 10]
Y = np.array([[c in t["genres"] for c in classes] for t in labels])
groups = np.array([(t["artist"] or t["id"]).lower() for t in labels])
print("%d tracks with embeddings" % len(labels))
print("%-18s %6s %6s %6s" % ("class", "hand", "emb", "both"))
for j, c in enumerate(classes):
    if Y[:, j].sum() < 8:
        continue
    scores = {k: np.zeros(len(labels)) for k in ("hand", "emb", "both")}
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(X, Y[:, j], groups):
        imp = SimpleImputer(strategy="median").fit(X[tr])
        sx = StandardScaler().fit(imp.transform(X[tr]))
        xh_tr, xh_te = sx.transform(imp.transform(X[tr])), sx.transform(imp.transform(X[te]))
        se = StandardScaler().fit(E[tr])
        pca = PCA(64, random_state=0).fit(se.transform(E[tr]))
        e_tr, e_te = pca.transform(se.transform(E[tr])), pca.transform(se.transform(E[te]))
        e_sd = e_tr.std(0) + 1e-9
        e_tr, e_te = e_tr / e_sd, e_te / e_sd
        for key, (a_, b_) in {"hand": (xh_tr, xh_te), "emb": (e_tr, e_te), "both": (np.hstack([xh_tr, e_tr]), np.hstack([xh_te, e_te]))}.items():
            scores[key][te] = LogisticRegression(C=0.1 if key != "hand" else 0.3, class_weight="balanced", max_iter=3000).fit(a_, Y[tr, j]).predict_proba(b_)[:, 1]
    print("%-18s %6.3f %6.3f %6.3f" % (c, ap(Y[:, j], scores["hand"]), ap(Y[:, j], scores["emb"]), ap(Y[:, j], scores["both"])))
