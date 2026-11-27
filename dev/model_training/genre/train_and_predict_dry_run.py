"""T13 prototype (DRY RUN ONLY, writes nothing to master.db): trains mean(LR,HGB) per class on all labelled tracks, takes per-class
thresholds for --precision (default .95) from the OOF scores (oof_lr_all.npy + oof_hgb_all.npy), and writes a tier report for every track
in genre_features.pkl.gz: debug/genre_training/dry_run_predictions.tsv. Tracks are scored with OOF probabilities if labelled (honest), else with the full model.
Riddim/Tearout: 'both' band .10-.90 from the pairwise rule is NOT applied here yet (see handoff 0e / T9).
Run: python dev/model_training/genre/train_and_predict_dry_run.py [--precision .95]"""

import _bootstrap
import argparse, gzip, json, pickle, warnings
import numpy as np
from lib.genre.classes import PLAYLIST_COUNTS, apply_label_overrides
from baseline_cross_validation import make_model, PREFIX_SETS, GT

warnings.filterwarnings("ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", type=float, default=0.95)
    a = ap.parse_args()
    feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
    labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats]
    names = [k for k, v in next(iter(feats.values())).items() if k != "versions" and isinstance(v, (int, float))]
    cols = [n for n in names if n.startswith(PREFIX_SETS["all"])]
    classes = [c for c, n in PLAYLIST_COUNTS.items() if n >= 10]
    mat = lambda ids: np.where(np.isfinite(m := np.array([[feats[i].get(n, np.nan) for n in cols] for i in ids], float)), m, np.nan)
    X = mat([t["id"] for t in labels])
    Y = np.array([[c in t["genres"] for c in classes] for t in labels], int)
    oof = (np.load(GT + "oof_lr_all.npy") + np.load(GT + "oof_hgb_all.npy")) / 2
    thr = {}
    for j, c in enumerate(classes):  # lowest threshold whose precision >= target with >= 5 hits
        best = None
        for t in np.unique(np.round(oof[:, j], 3))[::-1]:
            hit = oof[:, j] >= t
            if hit.sum() >= 5 and Y[hit, j].mean() >= a.precision:
                best = t
            elif hit.sum() >= 5 and best is not None and Y[hit, j].mean() < a.precision - 0.03:
                break
        thr[c] = best
    ids = list(feats)
    Xa = mat(ids)
    P = np.zeros((len(ids), len(classes)))
    pos = {i: k for k, i in enumerate(ids)}
    lab_idx = {t["id"]: k for k, t in enumerate(labels)}
    for j, c in enumerate(classes):
        if Y[:, j].sum() < 5:
            continue
        ms = [make_model(k).fit(X, Y[:, j]) for k in ("lr", "hgb")]
        P[:, j] = np.mean([m.predict_proba(Xa)[:, 1] for m in ms], axis=0)
    for i, k in lab_idx.items():
        P[pos[i]] = oof[k]
    with open(GT + "dry_run_predictions.tsv", "w") as f:
        f.write("id\ttier\tauto_classes\ttop_class\ttop_p\n")
        for r, i in enumerate(ids):
            auto = [c for j, c in enumerate(classes) if thr[c] is not None and P[r, j] >= thr[c]]
            if "UKG (4x4 only)" in auto and "2-Step" in auto:
                auto.remove("UKG (4x4 only)" if P[r, classes.index("UKG (4x4 only)")] < P[r, classes.index("2-Step")] else "2-Step")
            j = int(P[r].argmax())
            f.write("%s\t%s\t%s\t%s\t%.3f\n" % (i, "auto" if auto else "review", "|".join(auto), classes[j], P[r, j]))
    print({c: thr[c] for c in classes})
    print("thresholds for precision %.2f written; report -> %sdry_run_predictions.tsv" % (a.precision, GT))


main()
