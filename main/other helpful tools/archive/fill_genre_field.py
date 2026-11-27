#!/usr/bin/env python3
"""fill_genre_field.py - writes the Rekordbox Genre field of EVERY track in your library from the genre playlists it is in (personal tool, one-off / re-runnable).

Which playlists count: the genre classes of lib/genre/classes.py (Riddim, Tearout, Liquid Riddim, DnB, ...) plus EXTRA_GENRE_PLAYLISTS there
(Midtempo, Trap, Trance, Grime Acapellas, Pop Acapellas, Meme Songs, Sound Effects). The big 'Dubstep' superset playlist is NOT one of them.
Track in one class playlist -> Genre = that name; in several -> 'Riddim, Tearout' (always in the library's canonical order).
Track in none of them -> its Genre field is left alone. Tracks whose Genre already is right are not touched, so running it again is harmless.

  python fill_genre_field.py --dry-run     show what would change (counts + examples), write nothing
  python fill_genre_field.py               write it (master.db is backed up first, data/backups/genre; restart Rekordbox afterwards)"""

import argparse
from collections import Counter

import _bootstrap  # noqa: F401
from lib import console, exit_pause, paths


def main(argv=None):
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    arguments = argument_parser.parse_args(argv)

    from lib.genre.classes import PLAYLIST_COUNTS, EXTRA_GENRE_PLAYLISTS
    from lib.genre import review, review_db
    from lib.rekordbox import ground_truth, database as rekordbox_database
    from lib.genre import genre_prediction

    environment = ground_truth.load_env(paths.ENV_FILE)
    database_path = environment.get("REKORDBOX_DATABASE_PATH")
    key = environment.get("REKORDBOX_ENCRYPTION_KEY", "")
    if not database_path:
        raise SystemExit("Rekordbox database not set up: run SETUP again")
    database = rekordbox_database.open_database(database_path, key)
    adapter = review_db.RekordboxAdapter(database)

    classes_of = {}
    for name in list(PLAYLIST_COUNTS) + list(EXTRA_GENRE_PLAYLISTS):
        members = adapter.playlist_members(name)
        if members is None:
            print(f"  playlist '{name}' not found: skipped")
            continue
        for track_id in members:
            classes_of.setdefault(track_id, []).append(name)
    print(f"{len(classes_of)} track(s) are in at least one genre playlist.", flush=True)

    todo, unchanged, replaced = [], 0, Counter()
    for track_id, classes in classes_of.items():
        wanted, current = review.genre_text(classes), adapter.get_field(track_id, "genre")
        if current == wanted:
            unchanged += 1
            continue
        todo.append((track_id, wanted))
        if current:
            replaced[current] += 1
    combos = Counter(text for _, text in todo)
    print(f"{len(todo)} to write, {unchanged} already correct.")
    for text, n in combos.most_common():
        print(f"  {n:5d}  {text}")
    if replaced:
        print("Genre values that will be replaced: " + ", ".join(f"{name} x{n}" for name, n in replaced.most_common()))
    if arguments.dry_run or not todo:
        print(console.style("dry run: nothing written.", "yellow") if arguments.dry_run else "Nothing to do.")
        database.close()
        return True
    rekordbox_database.backup_master_database(database_path, genre_prediction.BACKUP_DIRECTORY)
    try:
        for track_id, text in todo:
            adapter.set_field(track_id, "genre", text)
        genre_prediction.commit(database, rekordbox_database)
    except Exception as exception:
        database.session.rollback()
        print(console.style(f"FAILED ({exception!r}); nothing was saved.", "red"))
        raise
    database.close()
    print(console.style(f"Genre field written for {len(todo)} track(s).", "green"))
    console.restart_hint("restart Rekordbox to see the Genre values (add the Genre column in the track list if needed).")
    return True


if __name__ == "__main__":
    exit_pause.run(main)
