"""T12: label-noise review from the out-of-fold ensemble (mean LR+HGB, 185 feats). Writes debug/genre_training/label_review.txt:
  A) 'maybe misfiled': track IS in a class playlist but the model gives that class a very low score and another class a high one.
  B) 'maybe missing': track is NOT in the class playlist but the model scores it very high (class with n >= 30 only; Riddim excluded because of its size, shown separately).
Only suggestions: the user decides. Scores are model-internal (class-balanced), not probabilities of truth."""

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
name = lambda i: "%s - %s" % (labels[i]["artist"], labels[i]["title"])
top = lambda i: ", ".join("%s %.2f" % (classes[j], P[i, j]) for j in np.argsort(-P[i])[:3])
lines = ["A) MAYBE MISFILED (in the playlist, model strongly disagrees). Sorted by how sure the model is about something else.\n"]
rows = []
for j, c in enumerate(classes):
    if PLAYLIST_COUNTS[c] < 30:
        continue
    for i in np.where(Y[:, j] & (P[:, j] < 0.05) & ~(P[:, :] >= 0.5)[:, j])[0]:
        other = P[i].copy()
        other[j] = 0
        if other.max() >= 0.8:
            rows.append((other.max(), "%-18s %s   [model: %s]   [labels: %s]" % (c, name(i), top(i), ", ".join(labels[i]["genres"]))))
lines += [r for _, r in sorted(rows, reverse=True)[:80]]
lines.append("\nB) MAYBE MISSING FROM A PLAYLIST (not in it, model score >= 0.97; Riddim skipped)\n")
rows = []
for j, c in enumerate(classes):
    if c == "Riddim" or PLAYLIST_COUNTS[c] < 30:
        continue
    for i in np.where(~Y[:, j] & (P[:, j] >= 0.97))[0]:
        rows.append((P[i, j], "%-18s %s   [model: %s]   [labels: %s]" % (c, name(i), top(i), ", ".join(labels[i]["genres"]))))
lines += [r for _, r in sorted(rows, reverse=True)[:80]]
open(GT + "label_review.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines[:45]))
print("...", len(lines), "lines")
