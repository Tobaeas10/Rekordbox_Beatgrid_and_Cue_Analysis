"""cue_prediction.py - predict hot cues A-H and memory cues for tracks and write them into master.db (same selection options as predict_beatgrids_only.py).
Default selection: tracks added in the last 8 hours. WRITES by default (--dry-run = predict and report only).
Only tracks that the grid step analysed (data/state/beatgrid_analysis_state.json) are used: the grid stored in the track's ANLZ .DAT (PQTZ) is the scaffold, bar 0 = its first downbeat.

  python predict_cues_only.py                          last 8 h
  python predict_cues_only.py --since-hours 24
  python predict_cues_only.py --from 2026-11-01 --to 2026-11-09
  python predict_cues_only.py --playlist Dubstep       whole playlist
  python predict_cues_only.py --names "Strawman,Poison"
  python predict_cues_only.py --force                  redo tracks done before: deletes the cues THIS script wrote earlier (data/state/cue_analysis_state.json), rewrites them
  python predict_cues_only.py --dry-run

Safety: tracks that have ANY cue not written by this script are skipped (nothing of yours is ever overwritten or deleted); tracks with several tempo
sections / no constant grid.
New rows are clones of an existing DjmdCue of the same Kind (library colour convention). master.db is backed up first. Works with Rekordbox
open like the grid step (restart Rekordbox afterwards to see the cues). Hot cue Kind: A,B,C = 1,2,3; D..H = 5..9; memory = 0."""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from datetime import datetime, timezone
from pathlib import Path
from lib import timing_log, adaptive_workers, interactive_selection, paths
from lib.rekordbox.track_selection import add_selection_arguments

REPORT_DIRECTORY = paths.LOGS / "cues"
BACKUP_DIRECTORY = paths.BACKUPS / "cues"
HOT_CUE_KIND_BY_LETTER = {"A": 1, "B": 2, "C": 3, "D": 5, "E": 6, "F": 7, "G": 8, "H": 9}


@timing_log.job("cue")
def cue_job_function(job_arguments):
    """worker: features + prediction for one track -> (id, pred dict | dict(error=...))"""
    try:
        from lib.cues import cue_predictor

        track, error_message = cue_predictor.grid_features(job_arguments["src"], job_arguments["beats"], job_arguments["pl"])
        if track is None:
            return job_arguments["id"], dict(error=error_message)
        prediction = cue_predictor.predict(track)
        return job_arguments["id"], (dict(error="no prediction") if prediction is None else {field_name: (None if field_value is None else float(field_value)) for field_name, field_value in prediction.items()})
    except Exception as e:
        return job_arguments["id"], dict(error=repr(e)[:120])


def plan_cues(prediction, times, first_downbeat_index):
    """pred (bars) -> list of dict(kind,label,bar,ms) sorted by time. Hot cue letters + memory cues."""
    from lib.cues import cue_predictor

    hot_bars, memory_bars = cue_predictor.cues_for(prediction)
    planned_cues = [dict(kind=HOT_CUE_KIND_BY_LETTER[letter], label=letter, bar=float(bar), ms=int(round(cue_predictor.bar_ms(times, first_downbeat_index, bar)))) for letter, bar in sorted(hot_bars.items())]
    planned_cues += [dict(kind=0, label="memory", bar=float(bar), ms=int(round(cue_predictor.bar_ms(times, first_downbeat_index, bar)))) for bar in memory_bars]
    last_ms = times[-1]
    return sorted([cue for cue in planned_cues if 0 <= cue["ms"] <= last_ms], key=lambda cue: (cue["ms"], cue["kind"]))


def clone_cue(database, masterdb_models, template, content, cue, new_id, now):
    """New DjmdCue = copy of template's column values with identity/time fields replaced."""
    column_values = {column.name: getattr(template, column.name) for column in masterdb_models.DjmdCue.__table__.columns}
    cue_ms = cue["ms"]
    column_values.update(ID=str(new_id), ContentID=str(content.ID), ContentUUID=content.UUID, UUID=str(uuid.uuid4()), InMsec=cue_ms, InFrame=int(round(cue_ms * 150 / 1000.0)), InMpegFrame=0, InMpegAbs=0, OutMsec=-1, OutFrame=0, OutMpegFrame=0, OutMpegAbs=0, Kind=cue["kind"], ActiveLoop=0, Comment="", InPointSeekInfo="", OutPointSeekInfo="", rb_local_deleted=0, created_at=now, updated_at=now)
    return masterdb_models.DjmdCue(**column_values)


def write_track(database, masterdb_models, rekordbox_database, content, cues, templates, now):
    rows = []
    for cue in cues:
        template = templates.get(cue["kind"])
        if template is None:
            raise RuntimeError("no template cue for kind %d" % cue["kind"])
        row = clone_cue(database, masterdb_models, template, content, cue, database.generate_unused_id(masterdb_models.DjmdCue), now)
        if hasattr(rekordbox_database, "frame_of"):
            row.InFrame = rekordbox_database.frame_of(cue["ms"])
        database.add(row)
        rows.append(row)
    return rows


def find_templates(database, masterdb_models):
    """one template cue per Kind, taken from the library's MOST COMMON colour for that Kind (so A/B get the user's red/blue, not whatever old
    uncoloured cue happened to come first), preferring plain cues (OutMsec -1)."""
    from collections import defaultdict

    rows_by_kind = defaultdict(list)
    for cue_row in database.query(masterdb_models.DjmdCue).filter(masterdb_models.DjmdCue.rb_local_deleted == 0).all():
        rows_by_kind[int(cue_row.Kind or 0)].append(cue_row)
    templates_by_kind = {}
    for kind, kind_rows in rows_by_kind.items():
        plain_rows = [cue_row for cue_row in kind_rows if cue_row.OutMsec in (-1, None)] or kind_rows
        colour_counts = Counter((getattr(cue_row, "Color", None), getattr(cue_row, "ColorTableIndex", None)) for cue_row in plain_rows)
        # if kind != 0: print(f'  kind {kind}: colour (Color, ColorTableIndex) usage in library: {colour_counts.most_common(4)}')
        modal_colour = colour_counts.most_common(1)[0][0]
        templates_by_kind[kind] = next(cue_row for cue_row in plain_rows if (getattr(cue_row, "Color", None), getattr(cue_row, "ColorTableIndex", None)) == modal_colour)
    any_cue = next(iter(templates_by_kind.values()), None)
    return templates_by_kind, any_cue


def delete_own(database, masterdb_models, track_id, cue_ids):
    deleted_count = 0
    for cue_row in database.query(masterdb_models.DjmdCue).filter(masterdb_models.DjmdCue.ContentID == track_id).all():
        if str(cue_row.ID) in cue_ids:
            database.session.delete(cue_row)
            deleted_count += 1
    return deleted_count


def main(argv=None):
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(argument_parser)
    argument_parser.add_argument("--force", action="store_true", help="redo tracks done before (replaces the cues this script wrote earlier)")
    argument_parser.add_argument("--dry-run", action="store_true", help="predict and report, write nothing")
    argument_parser.add_argument("--no-waiting-note", action="store_true", help=argparse.SUPPRESS)  # the combined script prints the waiting note itself
    argument_parser.add_argument("--skip-review-wait", action="store_true", help=argparse.SUPPRESS)  # used by run_prediction_pipeline.py when genre prediction is switched off for a run
    adaptive_workers.add_argument(argument_parser)
    arguments, _ = argument_parser.parse_known_args(argv)
    controller = adaptive_workers.get_controller(arguments.force_number_of_jobs)  # starts measuring the load right away
    # grid-only flags are ignored so the same command line can be given to both steps
    from lib.rekordbox import ground_truth
    from lib.rekordbox import database as rekordbox_database
    from lib.cues import cue_export
    from lib.cues import cue_predictor
    from lib.rekordbox import track_selection
    from lib.rekordbox.database import DjmdContent

    environment = ground_truth.load_env(paths.ENV_FILE)
    database_path, key = rekordbox_database.credentials_from_env(environment)
    database = rekordbox_database.open_database(database_path, key)
    share = rekordbox_database.find_share_directory(database, database_path)
    state = paths.load_state(paths.CUE_STATE)
    with timing_log.span("cue", "select songs"):
        rows = track_selection.select(database, arguments, ground_truth, DjmdContent)
    beatgrid_state = paths.load_state(paths.BEATGRID_STATE)
    playlists_by_content_id = cue_export.playlist_map(database, ground_truth, rekordbox_database)
    existing_cue_ids = {}
    for cue_row in database.query(rekordbox_database.DjmdCue).filter(rekordbox_database.DjmdCue.rb_local_deleted == 0).all():
        existing_cue_ids.setdefault(str(cue_row.ContentID), []).append(str(cue_row.ID))
    skipped = Counter()
    jobs = []
    meta = {}
    genre_pending = {}
    if not arguments.skip_review_wait:
        from lib.genre.profile import genre_enabled

        if genre_enabled():
            from lib.genre import review as genre_review, review_db as genre_review_db

            genre_pending = genre_review_db.load_pending()
    for content_row in rows:
        track_id = str(content_row.ID)
        name = f"{ground_truth.artist_of(content_row)} - {content_row.Title}"
        own_cue_ids = set(state.get(track_id, {}).get("cue_ids", []))
        if track_id in state and not arguments.force:
            skipped["already done"] += 1
            continue
        if track_id in genre_pending:
            skipped["waiting for your genre review"] += 1
            continue
        if set(existing_cue_ids.get(track_id, [])) - own_cue_ids:
            skipped["has cues of its own"] += 1
            continue
        beatgrid_entry = beatgrid_state.get(track_id)
        if beatgrid_entry is None:
            skipped["not analysed by the grid step"] += 1
            continue
        if beatgrid_entry is not None and (beatgrid_entry.get("sections") or 1) > 1:
            skipped["several tempo sections"] += 1
            continue
        try:
            files = rekordbox_database.anlz_files(share, content_row)
            if "DAT" not in files:
                skipped["no DAT"] += 1
                continue
            beats = ground_truth.read_pqtz(files["DAT"].read_bytes())
            times, first_downbeat_index, multi = cue_predictor.grid_info(beats) if len(beats) >= 4 else (None, None, False)
            if first_downbeat_index is None or multi or not Path(content_row.FolderPath or "").is_file():
                skipped["no/non-constant grid or audio missing"] += 1
                continue
        except Exception as e:
            skipped["error " + repr(e)[:50]] += 1
            continue
        jobs.append(dict(id=track_id, src=str(content_row.FolderPath), beats=beats, pl=sorted(playlists_by_content_id.get(content_row.ID, []))))
        meta[track_id] = (content_row, name, times, first_downbeat_index, own_cue_ids)
    from lib import console

    console.selection_line(track_selection.describe(arguments), len(rows), len(jobs), skipped, arguments.dry_run)
    if genre_pending and skipped["waiting for your genre review"] and not arguments.no_waiting_note:
        print(genre_review.waiting_message(len(genre_pending)), flush=True)
    if not jobs:
        base_argv = list(sys.argv[1:] if argv is None else argv)
        if interactive_selection.should_ask(base_argv):
            new_argv = interactive_selection.ask(argument_parser, argument_parser.parse_known_args, base_argv, "Nothing to do for this selection.")
            if new_argv is not None:
                controller.stop()
                try:
                    database.close()
                except Exception:
                    pass
                return main(new_argv)
        controller.stop()
        return
    REPORT_DIRECTORY.mkdir(exist_ok=True)
    plans = []
    start_time = time.time()
    position = 0
    waiting_jobs = list(jobs)
    running = {}
    with adaptive_workers.pool(controller.maximum_workers) as executor:
        while waiting_jobs or running:
            controller.update(len(running))
            while waiting_jobs and len(running) < controller.allowed_workers():
                running[executor.submit(cue_job_function, waiting_jobs.pop(0))] = True
            finished, _ = wait(list(running), timeout=0.5, return_when=FIRST_COMPLETED) if running else (set(), time.sleep(0.1))
            for finished_future in finished:
                del running[finished_future]
                position += 1
                track_id, prediction = finished_future.result()
                content_row, name, times, first_downbeat_index, own_cue_ids = meta[track_id]
                if "error" in prediction:
                    skipped["predict: " + prediction["error"][:40]] += 1
                    print(f"[{position}/{len(jobs)}] " + console.style("FAILED ", "red") + f'{console.clean_name(name)}: {prediction["error"]}', flush=True)
                    continue
                cues = plan_cues(prediction, times, first_downbeat_index)
                plans.append(dict(id=track_id, name=name, pred=prediction, cues=cues))
                console.cue_line(position, len(jobs), name, prediction, len(cues))
    controller.stop()
    with open(REPORT_DIRECTORY / "phrase_cues.jsonl", "w", encoding="utf-8") as output_file:
        for plan in plans:
            output_file.write(json.dumps(plan, ensure_ascii=False) + "\n")
    if arguments.dry_run:
        print(f'Dry run: nothing written. {len(plans)} plan(s) in {REPORT_DIRECTORY / "phrase_cues.jsonl"}')
        return
    if not plans:
        return
    from pyrekordbox.masterdb import models as masterdb_models

    templates, any_cue = find_templates(database, masterdb_models)
    if any_cue is None:
        sys.exit("no existing cue in the library to clone from; create one hot cue and one memory cue manually in Rekordbox once")
    for kind in set(cue["kind"] for plan in plans for cue in plan["cues"]):
        if kind not in templates:
            templates[kind] = any_cue
            print(f"note: no existing cue of kind {kind}, cloning another kind (colour may differ)")
    rekordbox_database.backup_master_database(database_path, BACKUP_DIRECTORY)
    now = datetime.now(timezone.utc)
    written_count = replaced_count = 0
    wrote = {}
    for plan in plans:
        content_row, name, times, first_downbeat_index, own_cue_ids = meta[plan["id"]]
        try:
            replaced_count += delete_own(database, masterdb_models, plan["id"], own_cue_ids)
            newrows = write_track(database, masterdb_models, rekordbox_database, content_row, plan["cues"], templates, now)
            written_count += 1
            wrote[plan["id"]] = (plan, newrows)
        except Exception as e:
            database.session.rollback()
            print("FAILED", plan["name"], repr(e))
            break
    rekordbox_database.allow_commit_while_rekordbox_runs()
    with timing_log.span("cue", "db commit"):
        database.commit()
    for track_id, (plan, newrows) in wrote.items():
        state[track_id] = dict(name=plan["name"], done=datetime.now().isoformat(timespec="seconds"), cue_ids=[str(new_row.ID) for new_row in newrows], n_cues=len(newrows), D=plan["pred"]["D"], e1=plan["pred"]["e1"], H=plan["pred"]["H"], e2=plan["pred"]["e2"], conf_D=plan["pred"]["conf_D"], conf_e1=plan["pred"]["conf_e1"])
    paths.CUE_STATE.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")
    print(console.style(f"Cues written for {written_count} track(s)", "green") + f" in {time.time() - start_time:.0f} s" + (f" ({replaced_count} earlier cue(s) of this script replaced)" if replaced_count else "") + f". Backup: {BACKUP_DIRECTORY}")
    if written_count:
        console.restart_hint("restart Rekordbox to see the new cues.")
