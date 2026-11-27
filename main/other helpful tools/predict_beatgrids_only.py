"""predict_beatgrids_only.py - beat grids only: finds tempo + beat positions of the selected songs and writes the beat grid into Rekordbox.
Default selection: songs added in the last 8 hours. (Grid + genre + cues in one run: main/run_prediction_pipeline.py.)
Same song selection options as run_prediction_pipeline.py (--since-hours, --from/--to, --playlist, --names, --force, --dry-run); --help lists everything."""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process (set before numpy is imported anywhere)
    os.environ.setdefault(_variable, "1")
import _bootstrap  # noqa: F401
from lib import exit_pause
from lib.beatgrid import grid_prediction

if __name__ == "__main__":
    exit_pause.run(grid_prediction.main)
