"""genre_prediction.py - predicts the genre playlist(s) of new tracks and sorts them (OPTIONAL, personal: needs a genre profile, see docs/handoff_genre.md 5.6/5.7).
Without a profile in data/models/genre/local/ (or with GENRE_PREDICTION=off in data/.env) this script does nothing and the grid/cue scripts behave as always.
Run it AFTER the grid step and BEFORE the cue step (main/run_prediction_pipeline.py does all three in that order when a genre profile exists).

What it does, in this order:
  1. REVIEW SYNC: reads your review of earlier runs (tracks in the playlists 'Genre: Unsure' / 'Genre: Likely Wrong'; the prediction sits in their Genre field).
     Tracks you removed from the review playlists (or whose playlist you deleted) are filed into their final genre playlists: the Genre field as you left it
     (unchanged = prediction confirmed, edited names = your correction). Nothing is cleared. predicted-vs-final goes to logs/genre/genre_feedback.jsonl.
  2. PREDICT the selected new tracks from their stored beat grid (same selection options as the grid step).
     sure -> added to their genre playlists;  unsure -> 'Genre: Unsure';  likely wrong -> 'Genre: Likely Wrong' (check these first). Every predicted track gets its playlist name(s) in the Genre field.
  3. If tracks are still waiting for your review it says so. the cue step does not predict cues for those tracks until you reviewed them.

  python predict_genres_only.py                      last 8 h
  python predict_genres_only.py --since-hours 24 | --from D --to D | --playlist NAME | --names "a,b"
  python predict_genres_only.py --dry-run            predict and report, write nothing (sync is only simulated)
  python predict_genres_only.py --force              predict tracks again that were done before

Library tidy (T18, lib/rekordbox/library_tidy.py) runs twice per genre run: after the predictions were filed and once you finished reviewing (Dubstep = Riddim U Tearout,
All Songs, playlists sorted newest first). Standalone: main/other helpful tools/archive/tidy_library.py.
Safety: master.db is backed up before the first write (data/backups/genre). Rekordbox may stay open (like the other scripts), restart it to see the playlists and Genre values."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from datetime import datetime
from pathlib import Path

from lib import timing_log, adaptive_workers, console, interactive_selection, paths
from lib.rekordbox.track_selection import add_selection_arguments

BACKUP_DIRECTORY = paths.BACKUPS / "genre"
POLL_SECONDS = 15  # how often the review playlists are checked while waiting for your review
REPORT_DIRECTORY = paths.LOGS / "genre"


@timing_log.job("genre")
def genre_job_function(job_arguments):
    """worker: genre features of one track -> (id, features | None, error | None)"""
    try:
        from lib.genre import features

        extracted, error = features.extract_track_features(job_arguments["src"], job_arguments["beats"])
        return job_arguments["id"], extracted, error
    except Exception as exception:
        return job_arguments["id"], None, "exception: " + repr(exception)[:150]


def commit(database, rekordbox_database):
    rekordbox_database.allow_commit_while_rekordbox_runs()
    database.commit()


def run_tidy(adapter, database, rekordbox_database, when):
    """T18 (lib/rekordbox/library_tidy.py): Dubstep = Riddim U Tearout, All Songs, newest-first sorting. Never stops the pipeline."""
    from lib.rekordbox import library_tidy

    try:
        result = library_tidy.tidy(adapter)
        commit(database, rekordbox_database)
        print(f"{library_tidy.summary(result)}   ({when})", flush=True)
        if result["dubstep_added"] or result["all_added"] or result["sorted"]:
            console.restart_hint("restart Rekordbox to see the tidied playlists.")
    except Exception as exception:
        database.session.rollback()
        import traceback

        traceback.print_exc()
        print(console.style(f"Library tidy FAILED ({exception!r}); nothing was changed.", "red"), flush=True)


def sync_review(adapter, dry_run):
    """Step 1. Returns (n_done, waiting ids). Prints what happened."""
    from lib.genre import review_db

    if not review_db.load_pending():
        return 0, []
    done, waiting, invalid = review_db.sync(adapter, dry_run=dry_run)
    stats = Counter(status for _, status, _ in done)
    if done:
        print(f"Genre review processed{' (dry run, nothing written)' if dry_run else ''}: {len(done)} track(s) filed ({stats.get('confirmed', 0)} confirmed, {stats.get('corrected', 0)} corrected by you)", flush=True)
    for track_id, note in invalid:
        print(f"  track {track_id} stays pending: {note}", flush=True)
    if review_db.GONE:
        print(f"  {len(review_db.GONE)} pending track(s) no longer exist in master.db (deleted or re-imported) and were dropped from the review list: " + ", ".join(name or tid for tid, name in review_db.GONE[:5]) + (" ..." if len(review_db.GONE) > 5 else ""), flush=True)
    return len(done) + len(review_db.GONE), waiting


def select_jobs(database, arguments, state, pending, ground_truth, rekordbox_database, share):
    from lib.rekordbox import track_selection
    from lib.rekordbox.database import DjmdContent

    rows = track_selection.select(database, arguments, ground_truth, DjmdContent)
    beatgrid_state = paths.load_state(paths.BEATGRID_STATE)
    skipped, jobs, names = Counter(), [], {}
    for content_row in rows:
        track_id = str(content_row.ID)
        names[track_id] = f"{ground_truth.artist_of(content_row)} - {content_row.Title}"
        if track_id in pending:
            skipped["waiting for your review"] += 1
            continue
        if track_id in state and not arguments.force:
            skipped["already done"] += 1
            continue
        if track_id not in beatgrid_state:
            skipped["not analysed by the grid step"] += 1
            continue
        try:
            files = rekordbox_database.anlz_files(share, content_row)
            if "DAT" not in files:
                skipped["no DAT"] += 1
                continue
            beats = ground_truth.read_pqtz(files["DAT"].read_bytes())
            if len(beats) < 64 or not Path(content_row.FolderPath or "").is_file():
                skipped["no usable grid or audio missing"] += 1
                continue
        except Exception as exception:
            skipped["error " + repr(exception)[:50]] += 1
            continue
        jobs.append(dict(id=track_id, src=str(content_row.FolderPath), beats=beats))
    return rows, jobs, names, skipped


TIER_LOOK = {"wrong": ("LIKELY WRONG", "red", "!"), "unsure": ("unsure", "yellow", "?"), "auto": ("sure", "green", "+")}


def show_results(results, names):
    """Compact list, most important first: likely wrong (check these first), unsure, then the sure ones."""
    if not results:
        return
    counts = Counter(r["tier"] for r in results)
    print("Genre: " + ", ".join(console.style(f"{counts[t]} {TIER_LOOK[t][0]}", TIER_LOOK[t][1]) for t in ("auto", "unsure", "wrong") if counts[t]), flush=True)
    for tier in ("wrong", "unsure", "auto"):
        for r in sorted((r for r in results if r["tier"] == tier), key=lambda r: names[r["id"]]):
            label, colour, mark = TIER_LOOK[tier]
            guess = ", ".join(r["classes"]) or "none"
            if tier != "auto" and r["classes"]:
                guess += f" ({r['probs'].get(r['classes'][0], 0):.2f})"
            print(f"  {console.style(mark + ' ' + label.ljust(12), colour)} {guess.ljust(24)} {console.clean_name(names[r['id']])}", flush=True)


def main(argv=None):
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(argument_parser)
    argument_parser.add_argument("--force", action="store_true", help="predict tracks again that were done before")
    argument_parser.add_argument("--dry-run", action="store_true", help="predict and report, write nothing")
    argument_parser.add_argument("--wait-only", action="store_true", help=argparse.SUPPRESS)  # used by run_prediction_pipeline.py: process the review and wait until every pending track is reviewed
    argument_parser.add_argument("--no-wait", action="store_true", help=argparse.SUPPRESS)  # used by run_prediction_pipeline.py: it waits itself, after the cue step
    adaptive_workers.add_argument(argument_parser)
    arguments, _ = argument_parser.parse_known_args(argv)  # unknown flags of the sibling scripts are ignored so one command line fits all

    from lib.genre.profile import genre_enabled

    if not genre_enabled():
        print("Genre prediction is off (no profile in data/models/genre/local/ or GENRE_PREDICTION=off): nothing to do.")
        return True
    from lib.genre import predictor as genre_predictor, review, review_db

    loaded = genre_predictor.load_predictor()
    if loaded is None:
        sys.exit("Genre profile found but its models are missing (data/models/genre/local/models.joblib): rebuild it with dev/model_training/genre/build_local_profile.py")
    profile = loaded[0]

    from lib.rekordbox import ground_truth
    from lib.rekordbox import database as rekordbox_database

    environment = ground_truth.load_env(paths.ENV_FILE)
    database_path, key = rekordbox_database.credentials_from_env(environment)
    with timing_log.span("genre", "open database"):
        database = rekordbox_database.open_database(database_path, key)
    share = rekordbox_database.find_share_directory(database, database_path)
    adapter = review_db.RekordboxAdapter(database)
    field = "genre"  # wip22: the prediction goes into the Rekordbox Genre field (profile tag_field is ignored)
    backed_up = False

    def ensure_backup():
        nonlocal backed_up
        if not backed_up and not arguments.dry_run:
            rekordbox_database.backup_master_database(database_path, BACKUP_DIRECTORY)
            backed_up = True

    # 1. review sync (always first: tracks you finished are filed now and their cues may run)
    if review_db.load_pending():
        ensure_backup()
    pending_before = review_db.load_pending()
    n_done = 0
    try:
        n_done, _ = sync_review(adapter, arguments.dry_run)
        if n_done and not arguments.dry_run:
            commit(database, rekordbox_database)
    except Exception as exception:
        database.session.rollback()
        review_db.save_pending(pending_before)
        import traceback

        traceback.print_exc()
        print(f"Review sync FAILED ({exception!r}); nothing was changed. Tracks stay pending.")
    if n_done and not arguments.dry_run and not review_db.load_pending():
        run_tidy(adapter, database, rekordbox_database, "after your review")

    def tidy_after_review():
        """fresh connection (the polling loop closes its own): tidy once everything is reviewed."""
        tidy_database = None
        try:
            tidy_database = rekordbox_database.open_database(database_path, key)
            ensure_backup()
            run_tidy(review_db.RekordboxAdapter(tidy_database), tidy_database, rekordbox_database, "after your review")
        except Exception as exception:
            print(console.style(f"Library tidy FAILED ({exception!r}).", "red"), flush=True)
        finally:
            try:
                tidy_database.close()
            except Exception:
                pass

    def wait_for_review():
        """Polls master.db until every pending track is reviewed (you removed it from the review playlists or deleted them); each poll files the finished ones.
        Returns True when nothing is pending any more, False when stopped with Ctrl+C."""
        nonlocal database
        pending = review_db.load_pending()
        if not pending:
            return True
        try:
            database.close()  # a fresh connection per check sees what Rekordbox wrote and does not block the commits
        except Exception:
            pass
        print(f"Checking your review every {POLL_SECONDS:g} s. Ctrl+C stops waiting (run the script again later: it continues from where you left).", flush=True)
        last_count, last_note, last_print, last_error = None, {}, 0.0, None
        try:
            while True:
                pending = review_db.load_pending()
                if not pending:
                    print("All tracks reviewed.", flush=True)
                    tidy_after_review()
                    return True
                try:
                    database = rekordbox_database.open_database(database_path, key)
                    adapter = review_db.RekordboxAdapter(database)
                    ensure_backup()
                    done, waiting, invalid = review_db.sync(adapter)
                    if review_db.GONE:
                        print(f"  {len(review_db.GONE)} pending track(s) no longer exist in master.db and were dropped from the review list", flush=True)
                    if done:
                        commit(database, rekordbox_database)
                        stats = Counter(status for _, status, _ in done)
                        print(f"  {len(done)} track(s) filed ({stats.get('confirmed', 0)} confirmed, {stats.get('corrected', 0)} corrected by you)", flush=True)
                    playlists = {name: adapter.playlist_members(name) for name in review.REVIEW_PLAYLISTS.values()}
                except Exception as exception:
                    try:
                        database.session.rollback()
                        review_db.save_pending(pending)
                    except Exception:
                        pass
                    message = repr(exception)
                    if message != last_error:  # full traceback once per distinct error, not every 15 s
                        import traceback

                        traceback.print_exc()
                        last_error = message
                    print(f"  check failed ({message}); trying again", flush=True)
                    time.sleep(POLL_SECONDS)
                    continue
                finally:
                    try:
                        database.close()
                    except Exception:
                        pass
                for track_id, note in invalid:
                    if last_note.get(track_id) != note:
                        last_note[track_id] = note
                        print(f"  {pending[track_id].get('name') or track_id}: {note}  (fix the Genre field)", flush=True)
                remaining = len(review_db.load_pending())
                if remaining and (remaining != last_count or time.time() - last_print > 300):
                    where = ", ".join(f"'{name}': " + ("playlist not found" if members is None else f"{len(members)} track(s)") for name, members in playlists.items())
                    print(f"  still waiting for {remaining} track(s)   [{where}]", flush=True)
                    last_count, last_print = remaining, time.time()
                if not remaining:
                    print("All tracks reviewed.", flush=True)
                    tidy_after_review()
                    return True
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            print("\nStopped waiting. Run the script again later to file your review and continue with the cues.", flush=True)
            return False

    if arguments.wait_only:
        pending = review_db.load_pending()
        if pending:
            print(console.style(f"{len(pending)} track(s) still waiting for your genre review (review playlists: {', '.join(review.REVIEW_PLAYLISTS.values())}).", "yellow"), flush=True)
        return wait_for_review()

    # 2. predict new tracks
    state = paths.load_state(paths.GENRE_STATE)
    pending = review_db.load_pending()
    with timing_log.span("genre", "select songs"):
        rows, jobs, names, skipped = select_jobs(database, arguments, state, pending, ground_truth, rekordbox_database, share)
    from lib.rekordbox import track_selection

    console.selection_line(track_selection.describe(arguments), len(rows), len(jobs), skipped, arguments.dry_run)
    if not jobs:
        base_argv = list(sys.argv[1:] if argv is None else argv)
        if interactive_selection.should_ask(base_argv) and not rows:
            new_argv = interactive_selection.ask(argument_parser, argument_parser.parse_known_args, base_argv, "Nothing to do for this selection.")
            if new_argv is not None:
                try:
                    database.close()
                except Exception:
                    pass
                return main(new_argv)
    features_by_id, failures = {}, []
    if jobs:
        controller = adaptive_workers.get_controller(arguments.force_number_of_jobs)
        waiting_jobs, running, position = list(jobs), {}, 0
        with adaptive_workers.pool(controller.maximum_workers) as executor:
            while waiting_jobs or running:
                controller.update(len(running))
                while waiting_jobs and len(running) < controller.allowed_workers():
                    running[executor.submit(genre_job_function, waiting_jobs.pop(0))] = True
                finished, _ = wait(list(running), timeout=0.5, return_when=FIRST_COMPLETED) if running else (set(), time.sleep(0.1))
                for future in finished:
                    del running[future]
                    position += 1
                    track_id, extracted, error = future.result()
                    if extracted is None:
                        failures.append((track_id, error))
                        print(f"\r[{position}/{len(jobs)}] " + console.style("FAILED ", "red") + f"{console.clean_name(names[track_id])}: {error}" + " " * 10, flush=True)
                    else:
                        features_by_id[track_id] = extracted
                    if sys.stdout.isatty():
                        print(f"\r  analysing tracks: {position}/{len(jobs)}  ({controller.live_workers()} worker(s))   ", end="", flush=True)
                    elif position % 5 == 0 or position == len(jobs):
                        print(f"  analysed {position}/{len(jobs)}", flush=True)
        controller.stop()
        if sys.stdout.isatty():
            print()

    with timing_log.span("genre", "classifier predict (parent)"):
        results = genre_predictor.predict(loaded, features_by_id) if features_by_id else []
    REPORT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    show_results(results, names)
    with open(REPORT_DIRECTORY / "genre_predictions.jsonl", "a", encoding="utf-8") as log_file:
        for r in results:
            log_file.write(json.dumps(dict(r, name=names[r["id"]], dry_run=arguments.dry_run, time=time.time()), ensure_ascii=False) + "\n")
    if results and not arguments.dry_run:
        ensure_backup()
        pending_before = review_db.load_pending()
        try:
            with timing_log.span("genre", "publish playlists + commit"):
                counts = review_db.publish(adapter, results, field=field, names=names)
                commit(database, rekordbox_database)
            for r in results:
                state[r["id"]] = dict(name=names[r["id"]], done=datetime.now().isoformat(timespec="seconds"), tier=r["tier"], classes=r["classes"], cue_flags=genre_predictor.cue_flags(r["classes"], profile))
            paths.GENRE_STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
            print(f"  sorted: {counts['auto']} into their genre playlists; review playlists: {counts['unsure']} in '{review.REVIEW_PLAYLISTS['unsure']}', {counts['wrong']} in '{review.REVIEW_PLAYLISTS['wrong']}'", flush=True)
        except Exception as exception:
            database.session.rollback()
            print(f"Writing the genre playlists FAILED ({exception!r}); nothing was saved for these tracks, run again.")
            review_db.save_pending(pending_before)
    if results and not arguments.dry_run:
        run_tidy(adapter, database, rekordbox_database, "after the genre predictions")
    if failures:
        print(f"{len(failures)} track(s) could not be analysed and are left alone (retried next run).")
    pending = review_db.load_pending()
    if pending:
        print("\n" + console.style(review.waiting_message(len(pending)), "yellow"))
    if results and not arguments.dry_run:
        console.restart_hint("restart Rekordbox to see the new genre playlists and Genre values.")
    if pending and not arguments.no_wait and not arguments.dry_run:
        return wait_for_review()
    return not pending
