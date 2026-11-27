"""run_prediction_pipeline.py - the prediction pipeline for your new songs in ONE run: beat grids -> genres -> cues, with ONE table.
A song is 'done' when its grid is written, its cues are predicted and written, and master.db is committed (one commit per song). Writes (use --dry-run to test).
Song selection: default = added in the last 8 hours; --since-hours, --from/--to, --playlist, --names, --force (redo everything, replaces the cues this tool wrote earlier).
The number of parallel workers adapts to the free CPU and RAM (start with a third of the physical cores); --force-number-of-jobs N fixes it. All steps share the same workers.
Choose the tasks: --no-grid (skip the beat grids), --no-genre (skip the genre prediction), --no-cues (skip the cues). Any combination works, e.g. --no-grid --no-genre = cues only.
Grid options: --basic-only (never run the slower advanced timing model), --force-advanced (run it on every track), --no-cue-snapping (do not move your existing cues onto the new grid).
Songs with several tempo sections, or with cues of your own in Rekordbox, get a grid but no cues (the table says why); nothing of yours is ever overwritten.
The single steps also exist as small tools in "other helpful tools/" (predict_beatgrids_only.py, predict_genres_only.py, predict_cues_only.py).

GENRE (optional, only when a genre profile exists in data/models/genre/local/ and GENRE_PREDICTION is not off): the run becomes three steps because the cue models
need the genre first: 1. beat grids  2. genre prediction (your review of earlier runs is processed first; sure tracks are sorted, unsure ones go to the
'Genre: Unsure' / 'Genre: Likely Wrong' review playlists)  3. cues, except for tracks waiting for your genre review. Then the script keeps checking your review
(remove the tracks from the review playlists or delete them, Ctrl+C stops waiting) and predicts those tracks' cues as soon as you are done. Without a profile nothing changes."""

import os

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per worker process (set before numpy is imported anywhere)
    os.environ.setdefault(_variable, "1")
import sys
import _bootstrap  # noqa: F401
from lib import exit_pause
from lib.beatgrid import grid_prediction

TASK_FLAGS = ("--no-grid", "--no-genre", "--no-cues", "--timing")  # handled here, never forwarded to a step
GRID_ONLY_FLAGS = ("--no-cue-snapping", "--basic-only", "--force-advanced")  # the genre and cue steps do not know them


def split_argv(argv):
    """(arguments for the grid step, arguments for the genre + cue steps). Task flags are taken out first; grid-only flags stay away from the later steps."""
    grid = [a for a in argv if a not in TASK_FLAGS]
    later = [a for a in grid if a not in GRID_ONLY_FLAGS]
    return grid, later


def main():
    from lib.genre.profile import genre_enabled

    argv = sys.argv[1:]
    timing = "--timing" in argv
    if timing:
        from lib import timing_log, paths as _paths

        print("Timing build: per-job and per-phase timings are recorded; a table follows at the end. Log:", timing_log.enable(_paths.LOGS / "timing"), flush=True)
    try:
        return run(argv, genre_enabled)
    finally:
        if timing:
            timing_log.print_summary()


def run(argv, genre_enabled):
    if any(a in ("-h", "--help") for a in argv):
        return grid_prediction.run_with_cues(argv, description=__doc__)
    do_grid, do_genre, do_cues = "--no-grid" not in argv, "--no-genre" not in argv and genre_enabled(), "--no-cues" not in argv
    grid_argv, later_argv = split_argv(argv)
    if not (do_grid or do_genre or do_cues):
        print("Nothing to do: all three tasks are switched off (--no-grid --no-genre --no-cues).")
        return
    if not do_genre:  # no genre step: the classic run (grid and cues in one table), or one of its two halves
        if do_grid:
            return grid_prediction.run_with_cues(grid_argv + ([] if do_cues else ["--no-cues"]), description=__doc__)
        from lib.cues import cue_prediction

        return cue_prediction.main(later_argv + ["--skip-review-wait"])  # no genre step in this run: do not hold tracks back for a genre review
    from lib.genre import genre_prediction
    from lib.genre import review_db
    from lib.interactive_selection import SELECTION_OPTIONS

    selected_by_user = any(a.split("=")[0] in SELECTION_OPTIONS for a in argv)
    if not selected_by_user:
        later_argv = later_argv + ["--since-hours", "8"]  # same default as the grid step; also stops the genre/cue steps from asking interactively when there is nothing to do
    from lib import adaptive_workers, console, derived_cache

    derived_cache.clear()
    derived_cache.enable()  # decoded audio / band envelopes are reused by the next step instead of being computed again (deleted at the end)
    adaptive_workers.enable_sharing()  # the steps share ONE worker controller (keeps its worker count) and ONE pool of warm worker processes
    console.collect_hints = True  # one 'restart Rekordbox' note at the very end instead of one per step
    if review_db.load_pending() and not selected_by_user:
        grid_argv = grid_argv + ["--since-hours", "8"]  # tracks wait for your review: do not open the interactive 'nothing found, choose another selection' prompt of the grid step
    cue_argv = later_argv + ["--no-waiting-note"]
    total = 1 + do_grid + do_cues
    step = 0
    try:
        if do_grid:
            step += 1
            title = f"Step {step}/{total} - Beat grids"
            console.header(title, "Finds tempo + beat positions of the new songs and writes the beat grid into Rekordbox (needs Rekordbox's own analysis first).")
            grid_prediction.run_as_first_step(grid_argv, step_title=title)
        step += 1
        console.header(f"Step {step}/{total} - Genres", "Predicts each new song's genre and writes it into the Genre field. Sure songs go into their genre playlists, unsure ones into 'Genre: Unsure' / 'Genre: Likely Wrong' for you to check.")
        genre_prediction.main(later_argv + ["--no-wait"])
        if do_cues:
            from lib.cues import cue_prediction

            step += 1
            console.header(f"Step {step}/{total} - Cues", "Predicts hot cues + memory cues (drops, fakeouts) from the grid and the genre. Songs waiting for your genre review follow after your review.")
            cue_prediction.main(cue_argv)
            if review_db.load_pending():
                adaptive_workers.release_pool()  # no job runs while we wait for the user: give the worker processes' memory back
                console.header("Waiting for your genre review")
                if genre_prediction.main(later_argv + ["--wait-only"]):
                    console.header("Cues for the reviewed tracks")
                    cue_prediction.main(cue_argv + (["--since-hours", "72"] if not selected_by_user else []))  # a long review may outlast the 8 h window; finished tracks are skipped anyway
        elif review_db.load_pending():
            print("\n" + console.style(str(len(review_db.load_pending())), "bold") + " track(s) are waiting for your genre review. Run the pipeline again after the review.")
    finally:
        adaptive_workers.shutdown_sharing()
        derived_cache.disable_and_clear()
    if console.restart_hints:
        print("\n" + console.style("IMPORTANT: ", "bold", "yellow") + " ".join(h[0].upper() + h[1:] if i == 0 else h for i, h in enumerate(console.restart_hints)))


if __name__ == "__main__":
    exit_pause.run(main)
