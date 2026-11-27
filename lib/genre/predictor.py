"""Genre predictor runtime (spec 5.4-5.7): loads the LOCAL profile (lib/genre/profile.py) and its models, turns feature dicts into tiers.
Models: data/models/genre/local/models.joblib = {"columns": [...], "models": {class: [lr, hgb]}} (written by dev/model_training/genre/build_local_profile.py,
scikit-learn version must match requirements.txt).  (No Riddim/Tearout `both` band: the user decided in wip30 that a track belongs to ONE of the two; doubt is handled by the normal unsure/wrong tiers.)"""

import numpy as np
from lib.genre import review as R
from lib.genre.profile import LOCAL_PROFILE_DIR, load_profile

MODELS_FILE = LOCAL_PROFILE_DIR / "models.joblib"


def load_predictor():
    import joblib

    profile = load_profile()
    if profile is None or not MODELS_FILE.exists():
        return None
    return profile, joblib.load(MODELS_FILE)


def predict(predictor, feature_dicts):
    """feature_dicts: {track_id: features dict (lib.genre.features.extract_track_features)} -> [{id, tier, classes, reason, probs}]"""
    profile, bundle = predictor
    classes, columns = profile["classes"], bundle["columns"]
    ids = list(feature_dicts)
    X = np.array([[feature_dicts[i].get(c, np.nan) for c in columns] for i in ids], float)
    X = np.where(np.isfinite(X), X, np.nan)
    P = np.zeros((len(ids), len(classes)))
    for j, c in enumerate(classes):
        if c in bundle["models"]:
            P[:, j] = np.mean([m.predict_proba(X)[:, 1] for m in bundle["models"][c]], axis=0)
    out = []
    for r, i in enumerate(ids):
        tier, suggested, reason = R.tier_of(P[r], profile["thresholds_auto"], profile["thresholds_unsure"], classes, profile["disjoint_groups"], profile.get("allowed_pairs", R.DEFAULT_ALLOWED_PAIRS), profile.get("never_secondary", R.DEFAULT_NEVER_SECONDARY))
        out.append({"id": i, "tier": tier, "classes": suggested, "reason": reason, "probs": dict(zip(classes, np.round(P[r], 3).tolist()))})
    return out


def cue_flags(classes, profile):
    """Predicted classes -> the cue-model genre flag names (profile cue_flag_map; Dubstep := Riddim or Tearout, handoff D2)."""
    flags = {profile["cue_flag_map"][c] for c in classes if c in profile.get("cue_flag_map", {})}
    if "Riddim" in classes or "Tearout" in classes:
        flags.add("Dubstep")
    return sorted(flags)
