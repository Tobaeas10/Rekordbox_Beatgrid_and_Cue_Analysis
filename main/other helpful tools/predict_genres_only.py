"""predict_genres_only.py - genre prediction only (personal, needs a genre profile in data/models/genre/local/): processes your genre review and predicts new songs.
Waits for your genre review after predicting (the review playlists are checked every 15 s; Ctrl+C stops waiting).
Same song selection options as run_prediction_pipeline.py (--since-hours, --from/--to, --playlist, --names, --force, --dry-run); --help lists everything."""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process (set before numpy is imported anywhere)
    os.environ.setdefault(_variable, "1")
import _bootstrap  # noqa: F401
from lib import exit_pause
from lib.genre import genre_prediction

if __name__ == "__main__":
    exit_pause.run(genre_prediction.main)
