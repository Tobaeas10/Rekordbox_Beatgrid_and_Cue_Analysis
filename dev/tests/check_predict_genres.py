"""Offline checks for the genre step wiring (no Rekordbox, no audio). Run from repo root: python dev/tests/check_predict_genres.py"""

import _bootstrap, sys, pathlib, tempfile
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(_bootstrap.ROOT / "main"))
from lib.genre import predictor as P, review_db as D, review as R
import run_prediction_pipeline as launcher

# 1. launcher splits command lines: task flags are never forwarded, grid-only flags never reach the genre/cue steps
g, l = launcher.split_argv(["--since-hours", "24", "--no-cues", "--dry-run", "--basic-only", "--timing"])
assert g == ["--since-hours", "24", "--dry-run", "--basic-only"], g
assert l == ["--since-hours", "24", "--dry-run"], l
g, l = launcher.split_argv(["--no-grid", "--no-genre", "--names", "a,b", "--no-cue-snapping"])
assert g == ["--names", "a,b", "--no-cue-snapping"] and l == ["--names", "a,b"]

# 2. predictor on a tiny synthetic model -> tiers -> publish with a fake adapter
rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
y = (X[:, 0] > 0).astype(int)
classes = ["Riddim", "Tearout"]
bundle = {"columns": ["a", "b"], "models": {"Riddim": [LogisticRegression().fit(X, y)], "Tearout": [LogisticRegression().fit(X, 1 - y)]}}
profile = {"classes": classes, "thresholds_auto": {"Riddim": 0.9, "Tearout": 0.9}, "thresholds_unsure": {"Riddim": 0.6, "Tearout": 0.6}, "disjoint_groups": [], "cue_flag_map": {"Riddim": "Riddim", "Tearout": "Tearout"}}
res = P.predict((profile, bundle), {"1": {"a": 5, "b": 0}, "2": {"a": 0.3, "b": 0}, "3": {"a": 0, "b": 0}})
tiers = {r["id"]: r["tier"] for r in res}
assert tiers["1"] == "auto" and tiers["2"] in ("unsure", "wrong") and tiers["3"] == "wrong", tiers
assert P.cue_flags(["Riddim"], profile) == ["Dubstep", "Riddim"]
print("predict_genres checks OK", tiers)

# 3. console output helpers (wip20)
from lib import console
from lib.genre import genre_prediction as predict_genres

assert console.clean_name("  - JUB & RENZO - NEXHYP") == "JUB & RENZO - NEXHYP" and console.clean_name("Dubruvvas  - Lmk") == "Dubruvvas - Lmk"
console.cue_line(1, 6, " - KLAP x SARKASM - RPG", dict(D=16, e1=80, H=96, e2=160, fk1=16.5, conf_D=1.0, conf_e1=0.97), 15)
console.cue_line(2, 6, "Skrillex, Hamdi - Push", dict(D=16, e1=32, H=None, e2=None, fk1=None, conf_D=1.0, conf_e1=0.5), 7)
console.selection_line("songs added in the last 8 hours", 20, 6, {"waiting for your genre review": 14})
predict_genres.show_results([dict(id="1", tier="wrong", classes=["2-Step"], probs={"2-Step": 0.84}), dict(id="2", tier="auto", classes=["140"], probs={}), dict(id="3", tier="unsure", classes=["Riddim"], probs={"Riddim": 0.27})], {"1": "Dubruvvas  - Lmk", "2": "Skrillex, Hamdi - Push", "3": "Gentlemens Club - Bokeh"})
