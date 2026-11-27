"""Tests lib/genre/review_db.py with a fake adapter (no Rekordbox). Run from repo root."""

import _bootstrap, tempfile, pathlib
from lib.genre import review_db as D, review as R

tmp = pathlib.Path(tempfile.mkdtemp())
D.PENDING_FILE = tmp / "p.json"
D.FEEDBACK_FILE = tmp / "f.jsonl"


class Fake:
    def __init__(s):
        s.pl = {}
        s.f = {"1": "A - one", "2": "B - two", "3": "C - three", "4": "D - four"}

    def playlist_members(s, n):
        return s.pl.get(n)

    def add_to_playlist(s, n, t):
        s.pl.setdefault(n, set()).add(t)
        return True

    def get_field(s, t, f):
        return s.f[t]

    def exists(s, t):
        return t in s.f

    def set_field(s, t, f, v):
        s.f[t] = v


a = Fake()
res = [dict(id="1", tier="unsure", classes=["Riddim", "Liquid Riddim"]), dict(id="2", tier="unsure", classes=["DnB"]), dict(id="3", tier="wrong", classes=["Jungle"]), dict(id="4", tier="auto", classes=["Techno"])]
print(D.publish(a, res, field="comment"))
assert a.pl["Techno"] == {"4"} and a.pl[R.REVIEW_PLAYLISTS["unsure"]] == {"1", "2"} and a.f["1"].endswith("[predicted: Riddim, Liquid Riddim]")
assert D.sync(a)[1] == ["1", "2", "3"]  # all still in review playlists -> waiting
a.f["1"] = "A - one [predicted: riddim]"
a.f["2"] = "B - two [predicted: tearout, liquid dnb]"  # user edits
a.pl[R.REVIEW_PLAYLISTS["unsure"]] = set()
a.pl[R.REVIEW_PLAYLISTS["wrong"]].discard("3")  # user empties review playlists
a.f["3"] = "C - three [predicted: xyz]"
done, waiting, invalid = D.sync(a)
assert dict((t, s) for t, s, _ in done) == {"1": "corrected", "2": "corrected"} and waiting == ["3"] and invalid[0][0] == "3"
assert a.f["1"] == "A - one" and a.pl["Riddim"] == {"1"} and a.pl["Tearout"] == {"2"}
a.f["3"] = "C - three [predicted: jungle]"
done, waiting, _ = D.sync(a)
assert done == [("3", "confirmed", ["Jungle"])] and not waiting and a.f["3"] == "C - three" and not D.load_pending()
print("review_db checks OK, feedback lines:", len(open(D.FEEDBACK_FILE).readlines()))

# track deleted from the library while pending -> dropped, does not block or crash
res = [dict(id="1", tier="unsure", classes=["Riddim"]), dict(id="2", tier="unsure", classes=["DnB"])]
D.publish(a, res, field="comment")
del a.f["1"]
done, waiting, _ = D.sync(a)
assert D.GONE == [("1", "")] and waiting == ["2"] and "1" not in D.load_pending()
print("missing-track check OK")


# --- wip22: Genre field instead of the Comment tag ---
class FakeG(Fake):
    def __init__(s):
        super().__init__()
        s.g = {}

    def get_field(s, t, f):
        return s.g.get(t, "") if f == "genre" else s.f[t]

    def set_field(s, t, f, v):
        if f == "genre":
            s.g[t] = v
        else:
            s.f[t] = v


b = FakeG()
D.save_pending({})
res = [dict(id="1", tier="unsure", classes=["Riddim"]), dict(id="2", tier="wrong", classes=["Tearout", "Riddim"]), dict(id="3", tier="auto", classes=["Tearout", "Riddim"]), dict(id="4", tier="auto", classes=["DnB"])]
D.publish(b, res)
assert b.g == {"1": "Riddim", "2": "Riddim, Tearout", "3": "Riddim, Tearout", "4": "DnB"}, b.g  # every track gets its genre text, canonical order
assert b.f == {"1": "A - one", "2": "B - two", "3": "C - three", "4": "D - four"}  # Comment untouched
assert b.pl["Riddim"] == {"3"} and b.pl["Tearout"] == {"3"} and b.pl["DnB"] == {"4"} and b.pl[R.REVIEW_PLAYLISTS["unsure"]] == {"1"}
assert D.sync(b)[1] == ["1", "2"]  # still in review playlists
b.pl[R.REVIEW_PLAYLISTS["unsure"]] = set()
b.pl[R.REVIEW_PLAYLISTS["wrong"]] = set()
b.g["1"] = "tear"
b.g["2"] = ""  # 1: corrected by prefix, 2: field cleared = confirmed
done, waiting, inv = D.sync(b)
assert dict((t, s) for t, s, _ in done) == {"1": "corrected", "2": "confirmed"} and not waiting and not inv
assert b.g["1"] == "Tearout" and b.g["2"] == "Riddim, Tearout" and b.pl["Tearout"] == {"1", "2", "3"} and "Riddim" in b.pl and not D.load_pending()
assert R.genre_text(["Tearout", "Riddim"]) == "Riddim, Tearout" and R.decide_sync_genre(["Riddim"], "blah", False)[0] == "invalid"
print("genre-field checks OK")
