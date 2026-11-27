"""Unit checks for lib/genre/review.py (no data needed). Run from repo root: python dev/tests/check_review.py"""

import _bootstrap
from lib.genre import review as R

t = R.add_tag("Artist - Title (Remix) 2D", ["UKG (4x4 only)", "2-Step"])
assert t.endswith("[predicted: UKG (4x4 only), 2-Step]"), t
assert R.strip_tag(t) == "Artist - Title (Remix) 2D"
assert R.add_tag(t, ["Riddim"]).count("[predicted") == 1
assert R.read_tag(t) == ["UKG (4x4 only)", "2-Step"] and R.read_tag("plain") is None
assert R.resolve_names(["tear", "liquid r", "RIDDIM", "none"]) == (["Tearout", "Liquid Riddim", "Riddim"], [])
assert R.resolve_names(["liquid", "foo"])[1] == ["liquid", "foo"]  # ambiguous (Liquid Riddim / Liquid Dnb) and unknown are not guessed
# wip41: typo-tolerant correction of the Genre field (also to small playlists that are not predicted classes)
assert R.resolve_names(["breaks"]) == (["Breaks"], []) and R.resolve_names(["braeks"]) == (["Breaks"], []) and R.resolve_names(["tearot", "ridim"]) == (["Tearout", "Riddim"], [])
assert R.resolve_names(["ukg 4x4 only"]) == (["UKG (4x4 only)"], []) and R.resolve_names(["midtempo"]) == (["Midtempo"], [])
assert R.resolve_names(["xyz", "bass", "b", "liquid"])[1] == ["xyz", "bass", "b", "liquid"]  # unknown / ambiguous prefix are never guessed
assert R.decide_sync_genre(["Riddim"], "braeks", False) == ("corrected", ["Breaks"], "'braeks' read as Breaks")
assert R.decide_sync(["Riddim"], t, True)[0] == "waiting"
assert R.decide_sync(["UKG (4x4 only)", "2-Step"], t, False)[0] == "confirmed"
assert R.decide_sync(["Riddim"], "x [predicted: tearout, riddim]", False) == ("corrected", ["Tearout", "Riddim"], "")
assert R.decide_sync(["Riddim"], "x", False)[0] == "confirmed"
assert R.decide_sync(["Riddim"], "x [predicted: blah]", False)[0] == "invalid"
assert R.decide_sync(["Riddim"], "x [predicted: none]", False) == ("corrected", [], "")
cl = R.CLASSES
thr = {c: 0.9 for c in cl}
un = {c: 0.3 for c in cl}
p = [0.0] * len(cl)
p[0] = 0.95
assert R.tier_of(p, thr, un)[0] == "auto"
p[0] = 0.5
assert R.tier_of(p, thr, un)[0] == "unsure"
p[0] = 0.1
assert R.tier_of(p, thr, un)[0] == "wrong"
# wip19: single-class rule + allowed related pairs only
ix = {c: i for i, c in enumerate(cl)}


def row(**kw):
    r = [0.0] * len(cl)
    for k, v in kw.items():
        r[ix[k.replace("_", " ")]] = v
    return r


assert R.tier_of(row(Riddim=0.95, Tearout=0.95), thr, un)[1] == ["Riddim", "Tearout"]  # related pair, both super sure
assert R.tier_of(row(Riddim=0.95, Tearout=0.5), thr, un)[1] == ["Riddim"]  # second only when also above its auto threshold
assert R.tier_of(row(DnB=0.95, Jungle=0.97), thr, un)[1] == ["Jungle"]  # DnB x Jungle never
assert R.tier_of(row(**{"Liquid_Dnb/Jungle": 0.96, "DnB": 0.95}), thr, un)[1] == ["Liquid Dnb/Jungle", "DnB"]
assert R.tier_of(row(**{"UKG_(4x4 only)": 0.96, "Liquid_Riddim": 0.95}), thr, un)[1] == ["UKG (4x4 only)"]  # unrelated: single
assert R.tier_of(row(**{"2-Step": 0.96, "UKG_(4x4 only)": 0.97}), thr, un)[1] == ["UKG (4x4 only)"]
assert R.tier_of(row(Riddim=0.99, White_Girl_Music=0.95), thr, un)[1] == ["Riddim"]  # White Girl Music never secondary
assert R.tier_of(row(White_Girl_Music=0.99, Riddim=0.95), thr, un)[1] == ["White Girl Music"]
t, c, why = R.tier_of(row(Riddim=0.5, Tearout=0.45), thr, un)
assert t == "unsure" and c == ["Riddim"]  # unsure: one class
t, c, why = R.tier_of(row(Riddim=0.1, Tearout=0.05), thr, un)
assert t == "wrong" and c == ["Riddim"]
print("review.py checks OK")
