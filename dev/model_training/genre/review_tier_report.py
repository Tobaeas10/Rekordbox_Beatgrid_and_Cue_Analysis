"""Measures the 3-tier genre review (auto / unsure / likely wrong) on out-of-fold scores (needs oof_lr_all.npy + oof_hgb_all.npy from
baseline_cross_validation.py --sets all). Thresholds are picked on the same OOF scores (optimistic, see handoff).
Run: python dev/model_training/genre/review_tier_report.py [--auto .95] [--unsure .9]"""

import _bootstrap
import argparse, json
import numpy as np
from lib.genre import review as R
from lib.genre.classes import apply_label_overrides
from baseline_cross_validation import GT

ap = argparse.ArgumentParser()
ap.add_argument("--auto", type=float, default=0.95)
ap.add_argument("--unsure", type=float, default=0.9)
a = ap.parse_args()
import gzip, pickle

feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats]
cl = R.CLASSES
Y = np.array([[c in t["genres"] for c in cl] for t in labels], int)
P = (np.load(GT + "oof_lr_all.npy") + np.load(GT + "oof_hgb_all.npy")) / 2
thr_a = {c: R.pick_threshold(P[:, j], Y[:, j], a.auto) for j, c in enumerate(cl)}
thr_u = {c: R.pick_threshold(P[:, j], Y[:, j], a.unsure, min_hits=3) for j, c in enumerate(cl)}
tiers = [R.tier_of(P[i], thr_a, thr_u) for i in range(len(labels))]
n = len(labels)
print("%d tracks, auto precision target %.2f, unsure precision target %.2f" % (n, a.auto, a.unsure))
print("class thresholds auto / unsure:")
[print("  %-18s %s / %s" % (c, thr_a[c], thr_u[c])) for c in cl]
for tier in ("auto", "unsure", "wrong"):
    idx = [i for i, t in enumerate(tiers) if t[0] == tier]
    if not idx:
        print(tier, 0)
        continue
    exact = np.mean([sorted(tiers[i][1]) == sorted(c for c, y in zip(cl, Y[i]) if y) for i in idx])
    top1 = np.mean([Y[i, cl.index(tiers[i][1][0])] == 1 for i in idx])
    anyhit = np.mean([any(Y[i, cl.index(c)] for c in tiers[i][1]) for i in idx])
    print("%-7s %4d tracks (%4.1f%%): suggestion exactly right %4.1f%%, first suggestion in truth %4.1f%%, any suggestion in truth %4.1f%%" % (tier, len(idx), 100 * len(idx) / n, 100 * exact, 100 * top1, 100 * anyhit))
auto_idx = [i for i, t in enumerate(tiers) if t[0] == "auto"]
fp = [i for i in auto_idx if any(not Y[i, cl.index(c)] for c in tiers[i][1])]
miss = [i for i in auto_idx if sorted(tiers[i][1]) != sorted(c for c, y in zip(cl, Y[i]) if y) and i not in fp]
print("auto tracks with a WRONG class added (fished out later): %d of %d (%.1f%% of all tracks); only a class MISSED (e.g. Liquid Riddim also in Riddim): %d" % (len(fp), len(auto_idx), 100 * len(fp) / n, len(miss)))
