"""Offline check of which steps main/run_prediction_pipeline.py starts for which flags (steps are replaced by recorders; nothing touches Rekordbox).
Run from the repo root: python dev/tests/check_pipeline_routing.py"""

import _bootstrap, sys

sys.path.insert(0, str(_bootstrap.ROOT / "main"))
import run_prediction_pipeline as pipeline
from lib.beatgrid import grid_prediction
from lib.cues import cue_prediction
from lib.genre import genre_prediction, review_db
from lib import adaptive_workers, derived_cache

calls = []
grid_prediction.run_with_cues = lambda argv, description=None: calls.append(("grid+cues", list(argv)))
grid_prediction.run_as_first_step = lambda argv, step_title=None: calls.append(("grid", list(argv)))
genre_prediction.main = lambda argv=None: calls.append(("genre", list(argv))) or True
cue_prediction.main = lambda argv=None: calls.append(("cues", list(argv)))
review_db.load_pending = lambda: {}
for module, names in ((derived_cache, ("clear", "enable", "disable_and_clear")), (adaptive_workers, ("enable_sharing", "release_pool", "shutdown_sharing"))):
    for name in names:
        setattr(module, name, lambda *a, **k: None)


def run(argv, genre):
    calls.clear()
    pipeline.run(argv, lambda: genre)
    return [(name, argv) for name, argv in calls]


def names(argv, genre):
    return [name for name, _ in run(argv, genre)]


assert names([], False) == ["grid+cues"]
assert run(["--no-cues"], False)[0][1] == ["--no-cues"]
assert names(["--no-grid"], False) == ["cues"] and "--skip-review-wait" in calls[0][1]
assert names(["--no-grid", "--no-cues"], False) == []
assert names([], True) == ["grid", "genre", "cues"]
assert names(["--no-grid"], True) == ["genre", "cues"]
assert names(["--no-cues"], True) == ["grid", "genre"]
assert names(["--no-genre"], True) == ["grid+cues"]
assert names(["--no-genre", "--no-grid"], True) == ["cues"]
assert names(["--no-grid", "--no-cues"], True) == ["genre"]
assert names(["--no-grid", "--no-genre", "--no-cues"], True) == []
steps = dict(run(["--basic-only", "--since-hours", "5", "--no-cue-snapping"], True))
assert steps["grid"] == ["--basic-only", "--since-hours", "5", "--no-cue-snapping"], steps
assert "--basic-only" not in steps["genre"] and "--no-cue-snapping" not in steps["cues"] and "--no-wait" in steps["genre"] and "--no-waiting-note" in steps["cues"], steps
print("pipeline routing checks OK")
