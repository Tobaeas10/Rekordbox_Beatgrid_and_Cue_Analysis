"""T7: baseline out-of-fold CV for the genre classifier (docs/handoff_genre.md sections 5-6).
Feature sets: bpm (tp_*), bpm+loudness (tp_*, ld_*), all. One-vs-rest, grouped 5-fold by artist, out-of-fold probabilities only.
Run: python dev/model_training/genre/baseline_cross_validation.py [--model hgb|lr] [--min-tracks 10]"""

import _bootstrap
import argparse, gzip, json, pickle, warnings
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from lib.genre.classes import PLAYLIST_COUNTS, apply_label_overrides

warnings.filterwarnings("ignore")
GT = "debug/genre_training/"
PREFIX_SETS = {"bpm": ("tp_",), "bpm+loudness": ("tp_", "ld_"), "all": ("tp_", "rh_", "sp_", "ld_", "tx_", "tn_"), "all_no_tonal": ("tp_", "rh_", "sp_", "ld_", "tx_"), "all_no_texture": ("tp_", "rh_", "sp_", "ld_")}


def load():
    feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
    labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats]
    names = [k for k, v in next(iter(feats.values())).items() if k != "versions" and isinstance(v, (int, float))]
    return feats, labels, names


def make_model(kind):
    if kind == "lr":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, class_weight="balanced", max_iter=1000))
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=100, class_weight="balanced", random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hgb")
    ap.add_argument("--min-tracks", type=int, default=10)
    ap.add_argument("--sets", default="bpm,bpm+loudness,all_no_texture,all")
    a = ap.parse_args()
    feats, labels, names = load()
    classes = [c for c, n in PLAYLIST_COUNTS.items() if n >= a.min_tracks]
    Y = np.array([[c in t["genres"] for c in classes] for t in labels], dtype=int)
    groups = np.array([(t["artist"] or t["id"]).lower() for t in labels])
    print("%d tracks, %d classes, model=%s" % (len(labels), len(classes), a.model))
    for set_name, prefixes in PREFIX_SETS.items():
        if set_name not in a.sets.split(","):
            continue
        cols = [n for n in names if n.startswith(prefixes)]
        X = np.array([[feats[t["id"]].get(n, np.nan) for n in cols] for t in labels], dtype=float)
        X[~np.isfinite(X)] = np.nan
        P = np.zeros(Y.shape)
        for j, c in enumerate(classes):
            if Y[:, j].sum() < 5:
                continue
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(X, Y[:, j], groups):
                if Y[tr, j].sum() == 0:
                    continue
                m = make_model(a.model).fit(X[tr], Y[tr, j])
                P[te, j] = m.predict_proba(X[te])[:, 1]
        print("\n== %s (%d features) ==\n%-20s %5s %6s %6s %6s %6s" % (set_name, len(cols), "class", "n", "AP", "prec", "rec", "p@.9"))
        for j, c in enumerate(classes):
            pr, rc, _, _ = precision_recall_fscore_support(Y[:, j], P[:, j] >= 0.5, average="binary", zero_division=0)
            hi = P[:, j] >= 0.9
            p9 = Y[hi, j].mean() if hi.any() else float("nan")
            print("%-20s %5d %6.3f %6.3f %6.3f %6.3f (%d)" % (c, Y[:, j].sum(), average_precision_score(Y[:, j], P[:, j]), pr, rc, p9, hi.sum()))
        np.save("debug/genre_training/oof_%s_%s.npy" % (a.model, set_name.replace("+", "_")), P)


if __name__ == "__main__":
    main()
