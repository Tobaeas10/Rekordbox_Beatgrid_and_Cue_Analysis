"""Builds the user's LOCAL genre profile from the research data: needs debug/genre_training/{labels.json, genre_features.pkl.gz, oof_lr_all.npy, oof_hgb_all.npy}
(baseline_cross_validation.py --model lr|hgb --sets all). Writes data/models/genre/local/{profile.json, models.joblib} (git-ignored).
Run from repo root: python dev/model_training/genre/build_local_profile.py [--auto .98] [--unsure .9]   (~2 min)"""

import _bootstrap
import argparse, gzip, json, pickle, time, warnings
import numpy as np, joblib
from lib.genre import review as R
from lib.genre.classes import apply_label_overrides, CUE_MODEL_GENRE_FLAGS
from lib.genre.profile import LOCAL_PROFILE_DIR, PROFILE_FILE
from lib.genre.predictor import MODELS_FILE
from baseline_cross_validation import make_model, PREFIX_SETS, GT

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--auto", type=float, default=0.98)
ap.add_argument("--unsure", type=float, default=0.9)
a = ap.parse_args()
feats = pickle.load(gzip.open(GT + "genre_features.pkl.gz"))
labels = [t for t in apply_label_overrides(json.load(open(GT + "labels.json"))) if not t.get("excluded") and t["id"] in feats]
names = [k for k, v in next(iter(feats.values())).items() if k != "versions" and isinstance(v, (int, float))]
cols = [n for n in names if n.startswith(PREFIX_SETS["all"])]
cl = R.CLASSES
X = np.array([[feats[t["id"]].get(n, np.nan) for n in cols] for t in labels], float)
X = np.where(np.isfinite(X), X, np.nan)
Y = np.array([[c in t["genres"] for c in cl] for t in labels], int)
P = (np.load(GT + "oof_lr_all.npy") + np.load(GT + "oof_hgb_all.npy")) / 2
thr_a = {c: R.pick_threshold(P[:, j], Y[:, j], a.auto) for j, c in enumerate(cl)}
thr_u = {c: R.pick_threshold(P[:, j], Y[:, j], a.unsure, min_hits=3) for j, c in enumerate(cl)}
models = {c: [make_model(k).fit(X, Y[:, j]) for k in ("lr", "hgb")] for j, c in enumerate(cl) if Y[:, j].sum() >= 5}
LOCAL_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump({"columns": cols, "models": models}, MODELS_FILE)
profile = {
    "classes": cl,
    "thresholds_auto": {c: (None if v is None else float(v)) for c, v in thr_a.items()},
    "thresholds_unsure": {c: (None if v is None else float(v)) for c, v in thr_u.items()},
    "auto_precision": a.auto,
    "unsure_precision": a.unsure,
    "disjoint_groups": [list(g) for g in R.DEFAULT_DISJOINT],
    "allowed_pairs": [list(g) for g in R.DEFAULT_ALLOWED_PAIRS],
    "never_secondary": R.DEFAULT_NEVER_SECONDARY,
    "tag_field": "comment",
    "cue_flag_map": {c: c for c in cl if c in CUE_MODEL_GENRE_FLAGS},
    "trained_on": {"tracks": len(labels), "date": time.strftime("%Y-%m-%d"), "features": "all (%d)" % len(cols)},
}
PROFILE_FILE.write_text(json.dumps(profile, indent=1), encoding="utf-8")
print("profile written ->", PROFILE_FILE, "; models ->", MODELS_FILE)
