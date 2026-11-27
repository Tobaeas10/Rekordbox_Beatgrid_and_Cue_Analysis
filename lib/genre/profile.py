"""Genre profile = the personal part of genre prediction (spec: docs/handoff_genre.md section 5.7).
Public repo users get NO genre model: the genre step is simply off and grid/cue prediction behaves as before. A profile lives in
data/models/genre/local/ (git-ignored, never pushed) and holds profile.json (+ model files written by the training tool):
  {"classes": [...], "thresholds_auto": {class: thr|null}, "thresholds_unsure": {...}, "auto_precision": 0.98, "unsure_precision": 0.9,
   "disjoint_groups": [["UKG (4x4 only)", "2-Step"]],
   "tag_field": "comment", "cue_flag_map": {class: cue-model flag}, "trained_on": {"tracks": n, "date": "...", "features": "all"}}
Switch: GENRE_PREDICTION=on|off|auto in data/.env (default auto = on iff a profile exists). Anyone can train their own with
dev/tools/train_genre_model.py (T19, not written yet), which writes the local profile from THEIR playlists; nothing is blocked for them."""

import json, os
from lib.paths import MODELS_GENRE, load_env

LOCAL_PROFILE_DIR = MODELS_GENRE / "local"
PROFILE_FILE = LOCAL_PROFILE_DIR / "profile.json"
DEFAULTS = {"auto_precision": 0.98, "unsure_precision": 0.9, "tag_field": "comment", "disjoint_groups": []}


def load_profile():
    """-> dict (DEFAULTS filled in) or None when no local profile exists."""
    if not PROFILE_FILE.exists():
        return None
    return {**DEFAULTS, **json.loads(PROFILE_FILE.read_text(encoding="utf-8"))}


def genre_enabled():
    """True when the genre step should run: GENRE_PREDICTION=on (needs a profile, else False with a message upstream), off, or auto (profile present)."""
    mode = (os.environ.get("GENRE_PREDICTION") or load_env().get("GENRE_PREDICTION") or "auto").strip().lower()
    if mode == "off":
        return False
    return PROFILE_FILE.exists()
