#!/usr/bin/env python3
"""snap_cues_to_grid.py - snap memory cues, hot cues and loop ends to the beat grid, whole collection.

For every non-deleted track: read the beat times from the track's ANLZ .DAT (PQTZ) and move every cue whose nearest beat is
within CUE_SNAP_MARGIN_MS (default 10) onto that beat. Cues farther away stay untouched (unquantized vocal pickups etc).
Edited: djmdCue (InMsec/InFrame/OutMsec/OutFrame), ContentCue JSON, and the cue entries in the ANLZ files (PCOB/PCO2).
Settings come from data/.env (REKORDBOX_DATABASE_PATH, REKORDBOX_ENCRYPTION_KEY, CUE_SNAP_MARGIN_MS).
Safety: master.db is backed up to data/backups/snap/ and every ANLZ file is copied to data/backups/snap/anlz/ before it is rewritten.
Rekordbox must be closed (Windows check). Run:  python snap_cues_to_grid.py      (add --dry-run to only report)"""

import _bootstrap  # noqa: F401
import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from lib import exit_pause, paths
from lib.rekordbox import cue_snapping, database as rekordbox_database
from lib.rekordbox.cue_snapping import ContentCue, DjmdContent, DjmdCue

BACKUP = paths.BACKUPS / "snap"


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--dry-run", action="store_true")
    arguments = argument_parser.parse_args()
    environment_values = paths.load_env()
    database_path = environment_values.get("REKORDBOX_DATABASE_PATH")
    key = environment_values.get("REKORDBOX_ENCRYPTION_KEY", "")
    margin = int(environment_values.get("CUE_SNAP_MARGIN_MS") or 10)
    if not database_path:
        sys.exit("REKORDBOX_DATABASE_PATH missing (data/.env): run SETUP")
    if not arguments.dry_run and rekordbox_database.rekordbox_running():
        sys.exit("Rekordbox is running, close it first")

    database = rekordbox_database.open_database(database_path, key)
    share = rekordbox_database.find_share_directory(database, database_path)
    rows = [content_row for content_row in database.query(DjmdContent).all() if not content_row.rb_local_deleted]
    statistics = Counter()
    report = []
    pending = {}  # ANLZ path -> patched bytes
    start_time = time.time()
    for track_number, content_row in enumerate(rows, 1):
        files = rekordbox_database.anlz_files(share, content_row)
        if "DAT" not in files:
            statistics["tracks without ANLZ"] += 1
            continue
        beats = cue_snapping.beats_from_dat(files["DAT"].read_bytes())
        if not beats:
            statistics["tracks without grid"] += 1
            continue
        statistics["tracks"] += 1
        label = content_row.FolderPath or str(content_row.ID)
        content_id = str(content_row.ID)

        def fix(value):
            new_value = cue_snapping.snap(value, beats, margin)
            if new_value == value:
                statistics["cue values left (off grid or already on it)"] += 1
            else:
                statistics["cue values snapped"] += 1
                report.append(f"{label} | {value} -> {new_value} ({new_value - value:+d} ms)")
            return new_value

        for cue_row in database.query(DjmdCue).filter(DjmdCue.ContentID == content_id).all():
            if cue_row.InMsec is not None and cue_row.InMsec >= 0:
                new_value = fix(cue_row.InMsec)
                if new_value != cue_row.InMsec:
                    cue_row.InMsec, cue_row.InFrame = new_value, rekordbox_database.frame_of(new_value)
            if cue_row.OutMsec is not None and cue_row.OutMsec >= 0:
                new_value = fix(cue_row.OutMsec)
                if new_value != cue_row.OutMsec:
                    cue_row.OutMsec, cue_row.OutFrame = new_value, rekordbox_database.frame_of(new_value)
        for content_cue in database.query(ContentCue).filter(ContentCue.ContentID == content_id).all():
            try:
                data = json.loads(content_cue.Cues)
            except Exception:
                continue
            changed = False
            for cue in data:
                for field_name, frame_field in (("InMsec", "InFrame"), ("OutMsec", "OutFrame")):
                    value = cue.get(field_name)
                    if value is not None and value >= 0:
                        new_value = cue_snapping.snap(value, beats, margin)
                        if new_value != value:
                            cue[field_name], cue[frame_field], changed = new_value, rekordbox_database.frame_of(new_value), True
            if changed:
                content_cue.Cues = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
        for extension, path in files.items():
            if extension == "2EX":
                continue
            patched, changes = cue_snapping.snap_anlz(path.read_bytes(), beats, margin)
            if changes:
                pending[path] = patched
        if track_number % 200 == 0:
            print(f"  {track_number}/{len(rows)} tracks scanned...", flush=True)

    if not arguments.dry_run:
        (BACKUP / "anlz").mkdir(parents=True, exist_ok=True)
        rekordbox_database.backup_master_database(database_path, BACKUP)
        database.commit()
        for path, data in pending.items():
            backup_path = BACKUP / "anlz" / "_".join(path.parts[-3:])
            if not backup_path.exists():  # keep the oldest copy of each file
                shutil.copy2(path, backup_path)
            temporary_path = path.with_name(path.name + ".tmp")
            temporary_path.write_bytes(data)
            os.replace(temporary_path, path)
    database.close()
    paths.LOGS.mkdir(parents=True, exist_ok=True)
    report_path = paths.LOGS / f"snap_report_{time.strftime('%Y%m%d_%H%M%S')}{'_dryrun' if arguments.dry_run else ''}.txt"
    report_path.write_text(f"# margin {margin} ms, {'DRY RUN' if arguments.dry_run else 'applied'}\n" + "\n".join(report) + "\n", encoding="utf-8")
    print(f"\n{'DRY RUN - nothing written' if arguments.dry_run else 'Done'} in {time.time() - start_time:.0f}s, margin {margin} ms")
    for statistic_name, value in statistics.items():
        print(f"  {statistic_name}: {value}")
    print(f"  ANLZ files {'that would be ' if arguments.dry_run else ''}rewritten: {len(pending)}")
    print(f"  details: {report_path}")
    if not arguments.dry_run:
        print(f"  backups: {BACKUP}\nIMPORTANT: restart Rekordbox to see the changes.")


if __name__ == "__main__":
    exit_pause.run(main)
