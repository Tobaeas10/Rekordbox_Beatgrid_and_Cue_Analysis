"""T9: Riddim vs Tearout pairwise model (docs/handoff_genre.md 5.2). Trained/scored only on tracks in Riddim or Tearout.
Target: p(tearout | riddim-or-tearout). Reports OOF AP/AUC, and for border band [lo,hi] the share in `both` and error rate outside it.
Tracks in both playlists (12) are scored but counted as correct in either single decision."""

import _bootstrap
from lib.genre.classes import apply_label_overrides
import gzip, json, pickle, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
GT = "debug/genre_training/"
feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats and ({"Riddim", "Tearout"} & set(t["genres"]))]
names = [k for k, v in next(iter(feats.values())).items() if k != "versions" and isinstance(v, (int, float))]
X = np.array([[feats[t["id"]].get(n, np.nan) for n in names] for t in labels], dtype=float)
X[~np.isfinite(X)] = np.nan
tear = np.array(["Tearout" in t["genres"] for t in labels])
ridd = np.array(["Riddim" in t["genres"] for t in labels])
groups = np.array([(t["artist"] or t["id"]).lower() for t in labels])
print("tracks %d: riddim-only %d, tearout-only %d, both %d" % (len(labels), (ridd & ~tear).sum(), (tear & ~ridd).sum(), (tear & ridd).sum()))
P = {k: np.zeros(len(labels)) for k in ("lr", "hgb")}
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(X, tear, groups):
    lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)).fit(X[tr], tear[tr])
    hgb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=100, class_weight="balanced", random_state=0).fit(X[tr], tear[tr])
    P["lr"][te] = lr.predict_proba(X[te])[:, 1]
    P["hgb"][te] = hgb.predict_proba(X[te])[:, 1]
P["avg"] = (P["lr"] + P["hgb"]) / 2
only = ~(tear & ridd)
for k, p in P.items():
    print("%-4s AP(tearout) %.3f  AUC %.3f  (pure tracks only: AUC %.3f)" % (k, average_precision_score(tear, p), roc_auc_score(tear, p), roc_auc_score(tear[only], p[only])))
p = P["avg"]
print("\nlo   hi   both%%  wrong-single(of decided)  tearout-missed  riddim-as-tearout")
for lo, hi in ((0.5, 0.5), (0.35, 0.65), (0.25, 0.75), (0.15, 0.85), (0.1, 0.9), (0.05, 0.95)):
    both = (p >= lo) & (p <= hi)
    dec_t = p > hi
    dec_r = p < lo
    wrong = (dec_t & ~tear) | (dec_r & ~ridd)
    print("%.2f %.2f %5.1f%% %6.2f%% (%d/%d) %4d %4d" % (lo, hi, 100 * both.mean(), 100 * wrong.sum() / max(1, (~both).sum()), wrong.sum(), (~both).sum(), (dec_r & tear & ~ridd).sum(), (dec_t & ridd & ~tear).sum()))
np.save(GT + "oof_pairwise_avg.npy", p)
