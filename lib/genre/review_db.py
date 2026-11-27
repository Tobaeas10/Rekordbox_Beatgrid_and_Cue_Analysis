"""Genre review flow on top of lib/genre/review.py (spec: docs/handoff_genre.md 5.6). The logic works against a small adapter so it is
testable without Rekordbox (dev/tests/check_review_db.py). RekordboxAdapter is the real master.db implementation:
UNTESTED against a real master.db (pyrekordbox not available in the LLM sandbox) -> first run on a COPY with --dry-run, back up first, Rekordbox closed.
Pending state: data/state/genre_pending.json. Feedback log: logs/genre/genre_feedback.jsonl (predicted vs final per reviewed track)."""

import json, time, uuid
from datetime import datetime, timezone
from lib.paths import STATE_DIR, LOGS
from lib.genre import review as R

PENDING_FILE = STATE_DIR / "genre_pending.json"
FEEDBACK_FILE = LOGS / "genre" / "genre_feedback.jsonl"
FIELDS = {"comment": "Commnt", "title": "Title"}  # profile tag_field -> DjmdContent column


class RekordboxAdapter:
    """Real master.db access (pyrekordbox Rekordbox6Database). The caller commits (database.commit()) once at the end."""

    def __init__(self, database):
        from pyrekordbox.masterdb import models

        self.db, self.m = database, models
        self._genre_ids = {}  # genre name -> DjmdGenre.ID (cache)

    def _playlist(self, name):
        rows = self.db.query(self.m.DjmdPlaylist).filter(self.m.DjmdPlaylist.Name == name, self.m.DjmdPlaylist.Attribute == 0).all()
        return next((row for row in rows if not row.rb_local_deleted), None)  # soft-deleted playlists (removed in Rekordbox) do not count

    def _content(self, track_id):
        return self.db.query(self.m.DjmdContent).filter(self.m.DjmdContent.ID == str(track_id)).first()

    def playlist_members(self, name):
        """set of content ids, or None when the playlist does not exist (deleted by the user)."""
        playlist = self._playlist(name)
        if playlist is None:
            return None
        return {str(e.ContentID) for e in self.db.query(self.m.DjmdSongPlaylist).filter(self.m.DjmdSongPlaylist.PlaylistID == playlist.ID).all() if not e.rb_local_deleted}

    def add_to_playlist(self, name, track_id):
        playlist = self._playlist(name) or self.db.create_playlist(name)
        if str(track_id) in (self.playlist_members(name) or set()):
            return False
        content = self._content(track_id)
        if content is None:
            return False
        self.db.add_to_playlist(playlist, content)
        return True

    def _genre_id(self, name):
        """ID of the (not deleted) Rekordbox Genre entry called name; created when missing (soft-deleted entries are not reused)."""
        if name in self._genre_ids:
            return self._genre_ids[name]
        Genre = self.m.DjmdGenre
        row = next((r for r in self.db.query(Genre).filter(Genre.Name == name).all() if not r.rb_local_deleted), None)
        if row is None:
            now = datetime.now(timezone.utc)
            wanted = dict(ID=str(self.db.generate_unused_id(Genre)), Name=name, UUID=str(uuid.uuid4()), rb_local_deleted=0, created_at=now, updated_at=now)
            columns = {c.name for c in Genre.__table__.columns}
            row = Genre(**{k: v for k, v in wanted.items() if k in columns})
            self.db.session.add(row)
            self.db.session.flush()
        self._genre_ids[name] = str(row.ID)
        return self._genre_ids[name]

    def exists(self, track_id):
        """False when the track is no longer in master.db (deleted / re-imported under a new id)."""
        content = self._content(track_id)
        return content is not None and not getattr(content, "rb_local_deleted", 0)

    def get_field(self, track_id, field):
        content = self._content(track_id)
        if content is None:
            return ""
        if field == "genre":
            if not content.GenreID:
                return ""
            row = self.db.query(self.m.DjmdGenre).filter(self.m.DjmdGenre.ID == str(content.GenreID)).first()
            return (row.Name or "") if row is not None else ""
        return getattr(content, FIELDS[field], "") or ""

    def set_field(self, track_id, field, value):
        content = self._content(track_id)
        if content is None:
            return
        if field == "genre":
            if value:
                content.GenreID = self._genre_id(value)
            return
        setattr(content, FIELDS[field], value)


def load_pending():
    return json.loads(PENDING_FILE.read_text(encoding="utf-8")) if PENDING_FILE.exists() else {}


def save_pending(pending):
    PENDING_FILE.write_text(json.dumps(pending, indent=1, ensure_ascii=False), encoding="utf-8")


def publish(adapter, results, field="genre", dry_run=False, names=None):
    """results: [{id, tier, classes, reason}] from review.tier_of. field "genre" (default, wip22): EVERY track gets its predicted names in the Genre field;
    auto -> genre playlists now; unsure/wrong -> review playlist + pending (the user corrects the Genre field). Old field "comment"/"title": tag in that field.
    Tracks already pending are left alone. Returns counts."""
    pending, counts = load_pending(), {"auto": 0, "unsure": 0, "wrong": 0, "skipped_pending": 0}
    for r in results:
        tid = str(r["id"])
        if tid in pending:
            counts["skipped_pending"] += 1
            continue
        counts[r["tier"]] += 1
        if dry_run:
            continue
        if field == "genre":
            adapter.set_field(tid, "genre", R.genre_text(r["classes"]))
        if r["tier"] == "auto":
            for c in r["classes"]:
                adapter.add_to_playlist(c, tid)
            continue
        original = adapter.get_field(tid, field)
        if field != "genre":
            adapter.set_field(tid, field, R.add_tag(original, r["classes"]))
        adapter.add_to_playlist(R.REVIEW_PLAYLISTS[r["tier"]], tid)
        pending[tid] = {"predicted": r["classes"], "tier": r["tier"], "original": R.strip_tag(original) if field != "genre" else "", "field": field, "name": (names or {}).get(tid, ""), "time": time.time()}
    if not dry_run:
        save_pending(pending)
    return counts


GONE = []  # (track id, name) dropped by the last sync() because the track no longer exists in master.db
WAITING_WHY = {}  # track id -> why the last sync() left it pending (diagnostics for the waiting loop)


def sync(adapter, dry_run=False):
    """Process the user's review. Returns (done, still_waiting_ids, invalid) ; done = [(id, status, final_classes)]."""
    pending = load_pending()
    members = [adapter.playlist_members(name) for name in R.REVIEW_PLAYLISTS.values()]
    in_review = set().union(*[m for m in members if m])
    done, waiting, invalid = [], [], []
    WAITING_WHY.clear()
    GONE.clear()
    for tid, info in list(pending.items()):
        if hasattr(adapter, "exists") and not adapter.exists(tid):
            # deleted in Rekordbox or re-imported under a new id: nothing to file, it must not block the waiting loop forever
            GONE.append((tid, info.get("name", "")))
            if not dry_run:
                FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
                with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": tid, "tier": info["tier"], "predicted": info["predicted"], "final": None, "status": "track_missing", "time": time.time()}) + "\n")
                del pending[tid]
            continue
        decide = R.decide_sync_genre if info["field"] == "genre" else R.decide_sync  # entries from before wip22 still use the Comment tag
        status, final, note = decide(info["predicted"], adapter.get_field(tid, info["field"]), tid in in_review)
        if status == "waiting":
            WAITING_WHY[tid] = "still in a review playlist"
            waiting.append(tid)
            continue
        if status == "invalid":
            WAITING_WHY[tid] = note
            invalid.append((tid, note))
            waiting.append(tid)
            continue
        done.append((tid, status, final))
        if dry_run:
            continue
        for c in final:
            adapter.add_to_playlist(c, tid)
        if info["field"] == "genre":
            adapter.set_field(tid, "genre", R.genre_text(final))  # canonical spelling of what the user left (prefixes, order); the field is NOT cleared
        else:
            adapter.set_field(tid, info["field"], info["original"])
        FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": tid, "tier": info["tier"], "predicted": info["predicted"], "final": final, "status": status, "time": time.time()}) + "\n")
        del pending[tid]
    if not dry_run:
        save_pending(pending)
    return done, waiting, invalid
