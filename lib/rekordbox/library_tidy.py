"""T18 library tidy (personal, docs/handoff_genre.md): after the genre step sorted tracks into playlists,
  1. Dubstep   : every track in Riddim or Tearout is added to 'Dubstep' (add only, nothing is ever removed from it)
  2. All Songs : every track of the library is added to 'All Songs'
  3. sorting   : every normal playlist is sorted by date added, NEWEST FIRST (DjmdContent.StockDate = Rekordbox's 'Date Added' column, then created_at; ties keep their old order). NOT DateCreated: that is the file's own creation date and is older than StockDate for ~40% of tracks (wip26 fix).
     Not sorted: set playlists (= playlists that contain the marker track 'empty.mp3' whose title is only underscores; 'All Songs' contains it too but IS sorted),
     the review playlists ('Genre: ...', 'Beatgrid: ...'), 'Liquid Set' (SKIP_NAMES, user decision), and the divider playlists named only '___'.
Idempotent: a second run changes nothing. The caller commits. Pure helpers first (tested in dev/tests/check_library_tidy.py), DB layer below."""

import re
from collections import defaultdict

MARKER_RE = re.compile(r"_{3,}")
DIVIDER_RE = re.compile(r"_+")
SKIP_PREFIXES = ("Genre:", "Beatgrid:")
SKIP_NAMES = {"Liquid Set"}  # user decision (wip25): keeps its manual order although it has no marker track
DUBSTEP, ALL_SONGS, DUBSTEP_SOURCES = "Dubstep", "All Songs", ("Riddim", "Tearout")


def is_marker_title(title):
    return bool(MARKER_RE.fullmatch((title or "").strip()))


def date_key(stock_date, created_at):
    return (str(stock_date or ""), str(created_at or ""))


def skip_sorting(name, has_marker):
    """True for playlists that must keep their order."""
    if name in SKIP_NAMES or name.startswith(SKIP_PREFIXES) or DIVIDER_RE.fullmatch(name.strip() or "_"):
        return True
    return has_marker and name != ALL_SONGS


def new_track_numbers(entries, keys):
    """entries: [(entry_id, content_id, track_no)]; keys: content_id -> date_key. Returns [(entry_id, new_track_no)] for the entries whose number changes
    (newest first, numbers 1..n; equal dates keep their old relative order; unknown content sorts last)."""
    ordered = sorted(sorted(entries, key=lambda e: e[2]), key=lambda e: keys.get(e[1], ("", "")), reverse=True)
    return [(entry_id, position + 1) for position, (entry_id, _, track_no) in enumerate(ordered) if track_no != position + 1]


def tidy(adapter, dry_run=False):
    """Returns dict(dubstep_added, all_added, sorted=[names of playlists whose order changed], tracks_moved)."""
    database, models = adapter.db, adapter.m
    contents = {str(r.ID): r for r in database.query(models.DjmdContent).all() if not r.rb_local_deleted}
    keys = {track_id: date_key(r.StockDate or r.DateCreated, r.created_at) for track_id, r in contents.items()}
    marker_ids = {track_id for track_id, r in contents.items() if is_marker_title(r.Title)}

    def load():
        playlists = [p for p in database.query(models.DjmdPlaylist).filter(models.DjmdPlaylist.Attribute == 0).all() if not p.rb_local_deleted]
        entries = defaultdict(list)
        for e in database.query(models.DjmdSongPlaylist).all():
            if not e.rb_local_deleted:
                entries[str(e.PlaylistID)].append(e)
        return playlists, entries

    def members(playlists, entries, name):
        return {str(e.ContentID) for p in playlists if p.Name == name for e in entries[str(p.ID)]}

    playlists, entries = load()
    wanted_dubstep = set().union(*[members(playlists, entries, n) for n in DUBSTEP_SOURCES]) & set(contents)
    to_add = {DUBSTEP: sorted(wanted_dubstep - members(playlists, entries, DUBSTEP), key=lambda t: keys[t]), ALL_SONGS: sorted(set(contents) - members(playlists, entries, ALL_SONGS), key=lambda t: keys[t])}
    result = dict(dubstep_added=len(to_add[DUBSTEP]), all_added=len(to_add[ALL_SONGS]), sorted=[], tracks_moved=0)
    if not dry_run:
        for name, ids in to_add.items():
            if not ids:
                continue
            row = next((p for p in playlists if p.Name == name), None) or database.create_playlist(name)
            for track_id in ids:
                database.add_to_playlist(row, contents[track_id])
        database.session.flush()
        playlists, entries = load()
    for p in playlists:
        rows = entries[str(p.ID)]
        if skip_sorting(p.Name, any(str(e.ContentID) in marker_ids for e in rows)):
            continue
        changes = new_track_numbers([(e.ID, str(e.ContentID), e.TrackNo or 0) for e in rows], keys)
        if not changes:
            continue
        result["sorted"].append(p.Name)
        result["tracks_moved"] += len(changes)
        if not dry_run:
            by_id = {e.ID: e for e in rows}
            for entry_id, number in changes:
                by_id[entry_id].TrackNo = number
    return result


def summary(result):
    parts = [f"Dubstep +{result['dubstep_added']}", f"All Songs +{result['all_added']}", f"{len(result['sorted'])} playlist(s) re-sorted newest first ({result['tracks_moved']} track positions)"]
    return "Library tidy: " + ", ".join(parts)
