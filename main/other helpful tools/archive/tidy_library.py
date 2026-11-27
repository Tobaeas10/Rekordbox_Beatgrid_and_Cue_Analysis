#!/usr/bin/env python3
"""tidy_library.py - T18 library tidy on its own (personal; also runs automatically twice inside lib/genre/genre_prediction.py).
Dubstep = every Riddim / Tearout track (add only) ; All Songs = every track of the library ; every normal playlist sorted by date added, newest first
(set playlists = playlists containing the empty.mp3 marker track are left alone, except All Songs; 'Genre: ...' / 'Beatgrid: ...' review playlists too).
  python tidy_library.py --dry-run     show what would change, write nothing
  python tidy_library.py               do it (master.db is backed up first: data/backups/genre; restart Rekordbox afterwards)"""

import argparse
import _bootstrap  # noqa: F401
from lib import console, exit_pause, paths


def main(argv=None):
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--dry-run", action="store_true")
    arguments = argument_parser.parse_args(argv)
    from lib.genre import review_db
    from lib.rekordbox import ground_truth, database as rekordbox_database, library_tidy
    from lib.genre import genre_prediction

    environment = ground_truth.load_env(paths.ENV_FILE)
    database_path = environment.get("REKORDBOX_DATABASE_PATH")
    if not database_path:
        raise SystemExit("Rekordbox database not set up: run SETUP again")
    database = rekordbox_database.open_database(database_path, environment.get("REKORDBOX_ENCRYPTION_KEY", ""))
    adapter = review_db.RekordboxAdapter(database)
    if arguments.dry_run:
        result = library_tidy.tidy(adapter, dry_run=True)
        print(library_tidy.summary(result) + "   (dry run, nothing written)")
        if result["sorted"]:
            print("  would re-sort: " + ", ".join(result["sorted"]))
        database.close()
        return True
    rekordbox_database.backup_master_database(database_path, genre_prediction.BACKUP_DIRECTORY)
    genre_prediction.run_tidy(adapter, database, rekordbox_database, "manual run")
    database.close()
    return True


if __name__ == "__main__":
    exit_pause.run(main)
