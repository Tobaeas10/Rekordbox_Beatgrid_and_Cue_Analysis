"""T10: per-class coverage-vs-precision report from the saved out-of-fold probabilities (mean of LR and HGB, 'all' feature set).
For target precisions 98/95/90 %: lowest score threshold whose OOF precision (of tracks scoring >= threshold) reaches the target, and the resulting recall (= share of the class's tracks auto-sorted).
Thresholds are picked on OOF scores of the same data: slightly optimistic for small classes (needs confidence margin: require >= 5 positives above the threshold).
Writes debug/genre_training/threshold_report.json and prints a table. Run after baseline_cross_validation.py --model lr / --model hgb --sets all."""

import _bootstrap
import gzip, json, pickle
import numpy as np
from lib.genre.classes import PLAYLIST_COUNTS, apply_label_overrides

GT = "debug/genre_training/"
feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats]
classes = [c for c, n in PLAYLIST_COUNTS.items() if n >= 10]
Y = np.array([[c in t["genres"] for c in classes] for t in labels])
P = (np.load(GT + "oof_lr_all.npy") + np.load(GT + "oof_hgb_all.npy")) / 2
report = {}
auto95 = np.zeros(len(labels), bool)
print("%-18s %5s | %-26s | %-26s | %-26s" % ("class", "n", "prec>=98%: thr rec auto", "prec>=95%: thr rec auto", "prec>=90%: thr rec auto"))
for j, c in enumerate(classes):
    order = np.argsort(-P[:, j])
    y = Y[order, j]
    score = P[order, j]
    precision = np.cumsum(y) / np.arange(1, len(y) + 1)
    hits = np.cumsum(y)
    row = {}
    cells = []
    for target in (0.98, 0.95, 0.90):
        ok = np.where((precision >= target) & (hits >= 5))[0]
        if len(ok) == 0:
            row[str(target)] = None
            cells.append("%-26s" % "unreachable")
            continue
        k = ok[-1]
        thr = float(score[k])
        row[str(target)] = {"threshold": thr, "recall": float(hits[k] / y.sum()), "auto_count": int(k + 1)}
        cells.append("%.3f %5.1f%% %5d%12s" % (thr, 100 * hits[k] / y.sum(), k + 1, ""))
        if target == 0.95:
            auto95 |= P[:, j] >= thr
    report[c] = {"n": int(Y[:, j].sum()), **row}
    print("%-18s %5d | %s | %s | %s" % (c, Y[:, j].sum(), *cells))
print("\ntracks with >= 1 class above its 95%%-precision threshold: %.1f%% of %d" % (100 * auto95.mean(), len(labels)))
report["_share_tracks_with_auto95"] = float(auto95.mean())
json.dump(report, open(GT + "threshold_report.json", "w"), indent=1)
