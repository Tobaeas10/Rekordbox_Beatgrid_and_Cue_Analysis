"""predict_cues_only.py - cues only: predicts hot cues A-H and memory cues for songs whose grid was analysed earlier.
Default selection: songs added in the last 8 hours. (Grid + genre + cues in one run: main/run_prediction_pipeline.py.)
Same song selection options as run_prediction_pipeline.py (--since-hours, --from/--to, --playlist, --names, --force, --dry-run); --help lists everything."""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process (set before numpy is imported anywhere)
    os.environ.setdefault(_variable, "1")
import _bootstrap  # noqa: F401
from lib import exit_pause
from lib.cues import cue_prediction

if __name__ == "__main__":
    exit_pause.run(cue_prediction.main)
