"""Exports the genre labels of the library for the genre classifier (docs/handoff_genre.md, section 7). Rekordbox should be closed. Reads master.db only, no audio, takes seconds.

Writes into debug/genre_training/:
  labels.json           one row per track that is in at least one known genre playlist: id, artist, title, file path, bpm, genre playlists, all playlists, excluded flag
  playlist_overlap.txt  counts per playlist vs the screenshot, the playlist tree, the overlap matrix (how many tracks two playlists share) and unknown/missing names
Usage:  python dev/tools/export_genre_labels.py [--database-path P] [--encryption-key K]"""

import _bootstrap
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations

from lib import paths
from lib.genre import classes

OUT = paths.GENRE_TRAINING


def match_key(name):
    """Loose key so 'Liquid Dnb/Jungle' finds 'Liquid Dnb&Jungle' (file/UI naming differences)."""
    return re.sub(r"[^a-z0-9]+", " ", (name or "").lower().replace("&", " ")).strip()


def playlist_paths(playlists):
    """playlist id -> 'Folder/Sub/Name' using ParentID; Attribute 1 = folder (rows of folders have no tracks)."""
    by_id = {str(row.ID): row for row in playlists}

    def path_of(row, depth=0):
        parent = by_id.get(str(row.ParentID)) if depth < 10 and str(row.ParentID) not in ("root", "0", "None", "") else None
        return (path_of(parent, depth + 1) + "/" if parent is not None else "") + (row.Name or "")

    return {identifier: path_of(row) for identifier, row in by_id.items()}


def build_labels(playlists, song_playlists, contents, artist_of):
    """Pure function (testable without a database). Returns (rows, playlist_track_ids, notes)."""
    playlists = [row for row in playlists if not getattr(row, "rb_local_deleted", 0)]
    paths_of = playlist_paths(playlists)
    wanted = {match_key(name): name for name in classes.PLAYLIST_COUNTS}
    canonical_of_id = {}
    notes = []
    for row in playlists:
        canonical = wanted.get(match_key(row.Name))
        if canonical is not None and int(getattr(row, "Attribute", 0) or 0) != 1:
            if canonical in canonical_of_id.values():
                notes.append("DUPLICATE playlist name for %r: %s (both are used)" % (canonical, paths_of[str(row.ID)]))
            canonical_of_id[str(row.ID)] = canonical
            if row.Name != canonical:
                notes.append("name differs: Rekordbox %r is treated as %r" % (row.Name, canonical))
    names_of_content = defaultdict(set)
    all_names_of_content = defaultdict(set)
    tracks_of_playlist = defaultdict(set)
    name_of_id = {str(row.ID): (row.Name or "") for row in playlists}
    for entry in song_playlists:
        if getattr(entry, "rb_local_deleted", 0):
            continue
        playlist_id = str(entry.PlaylistID)
        content_id = str(entry.ContentID)
        if playlist_id in name_of_id:
            all_names_of_content[content_id].add(name_of_id[playlist_id])
        if playlist_id in canonical_of_id:
            names_of_content[content_id].add(canonical_of_id[playlist_id])
            tracks_of_playlist[canonical_of_id[playlist_id]].add(content_id)
    rows = []
    for content in contents:
        content_id = str(content.ID)
        if getattr(content, "rb_local_deleted", 0) or content_id not in names_of_content:
            continue
        artist = artist_of(content) or ""
        rows.append(dict(id=content_id, artist=artist, title=content.Title or "", path=str(content.FolderPath or ""), bpm=(content.BPM or 0) / 100.0, genres=sorted(names_of_content[content_id]), playlists=sorted(all_names_of_content[content_id]), excluded=classes.is_excluded(artist, content.Title or "")))
    notes += ["playlist from the list not found in master.db: %r" % name for name in classes.PLAYLIST_COUNTS if name not in canonical_of_id.values()]
    return rows, tracks_of_playlist, notes, paths_of, canonical_of_id


def report(rows, tracks_of_playlist, notes, paths_of, canonical_of_id, all_playlists):
    lines = ["GENRE LABEL EXPORT  (%d labelled tracks, %d excluded)" % (len(rows), sum(row["excluded"] for row in rows)), "", "notes:"] + ["  " + note for note in notes] + [""]
    lines.append("%-22s %8s %10s   %s" % ("playlist", "in DB", "screenshot", "tier(DB count)"))
    for name in sorted(classes.PLAYLIST_COUNTS, key=lambda key: -len(tracks_of_playlist.get(key, ()))):
        lines.append("%-22s %8d %10d   %s" % (name, len(tracks_of_playlist.get(name, ())), classes.PLAYLIST_COUNTS[name], classes.tier_of(name, len(tracks_of_playlist.get(name, ())))))
    lines += ["", "tracks per number of genre playlists: " + str(dict(sorted(Counter(len(row["genres"]) for row in rows).items()))), "", 'OVERLAP MATRIX (tracks in both playlists; only pairs with >= 1 shared track; "% of smaller" = share of the smaller playlist)']
    names = sorted(tracks_of_playlist, key=lambda key: -len(tracks_of_playlist[key]))
    shown = 0
    for first, second in combinations(names, 2):
        shared = len(tracks_of_playlist[first] & tracks_of_playlist[second])
        if shared:
            lines.append("  %-20s x %-20s %5d   (%.0f%% of smaller)" % (first, second, shared, 100.0 * shared / min(len(tracks_of_playlist[first]), len(tracks_of_playlist[second]))))
            shown += 1
    if not shown:
        lines.append("  (no overlaps)")
    lines += ["", "PLAYLIST TREE (all playlists of the library, folders marked; names not in classes.PLAYLIST_COUNTS are listed so we can see what else exists)"]
    for identifier, path in sorted(paths_of.items(), key=lambda item: item[1].lower()):
        lines.append("  %s%s" % (path, "   <- used as class %s" % canonical_of_id[identifier] if identifier in canonical_of_id else ""))
    return "\n".join(lines)


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--database-path")
    argument_parser.add_argument("--encryption-key")
    arguments = argument_parser.parse_args()
    from lib.rekordbox import ground_truth
    from lib.rekordbox import database as rekordbox_database

    environment = ground_truth.load_env(paths.ENV_FILE)
    database_path, key = arguments.database_path or environment.get("REKORDBOX_DATABASE_PATH"), arguments.encryption_key or environment.get("REKORDBOX_ENCRYPTION_KEY", "")
    if not database_path:
        sys.exit("REKORDBOX_DATABASE_PATH missing (.env or --database-path)")
    database = rekordbox_database.open_database(database_path, key)
    playlists = database.query(rekordbox_database.DjmdPlaylist).all()
    song_playlists = database.query(rekordbox_database.DjmdSongPlaylist).all()
    contents = database.query(rekordbox_database.DjmdContent).all()
    rows, tracks_of_playlist, notes, paths_of, canonical_of_id = build_labels(playlists, song_playlists, contents, rekordbox_database.artist_of)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "labels.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(rows, tracks_of_playlist, notes, paths_of, canonical_of_id, playlists)
    (OUT / "playlist_overlap.txt").write_text(text, encoding="utf-8")
    print(text.split("PLAYLIST TREE")[0])
    print("written: %s and %s" % (OUT / "labels.json", OUT / "playlist_overlap.txt"))


if __name__ == "__main__":
    main()
