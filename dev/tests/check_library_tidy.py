import _bootstrap
from lib.rekordbox import library_tidy as T

assert T.is_marker_title("______________________") and not T.is_marker_title("My_Song") and not T.is_marker_title("")
k = {"a": ("2026-01-01", "x"), "b": ("2026-03-01", "x"), "c": ("2026-03-01", "y"), "d": ("2025-05-05", "x")}
# entries (id, content, track_no): expected newest first: c(03-01 y), b(03-01 x), a, d
changes = dict(T.new_track_numbers([(1, "a", 1), (2, "b", 2), (3, "c", 3), (4, "d", 4)], k))
assert changes == {1: 3, 3: 1}, changes
assert dict(T.new_track_numbers([(3, "c", 1), (2, "b", 2), (1, "a", 3), (4, "d", 4)], k)) == {}, "already sorted -> no change (idempotent)"
# equal keys keep the old relative order
same = {"p": ("2026-01-01", "z"), "q": ("2026-01-01", "z")}
assert T.new_track_numbers([(10, "q", 1), (11, "p", 2)], same) == []
assert T.skip_sorting("Doubles", True) and not T.skip_sorting("All Songs", True) and not T.skip_sorting("Riddim", False)
assert T.skip_sorting("Genre: Unsure", False) and T.skip_sorting("________________", False)
assert T.skip_sorting("Liquid Set", False)
print("library_tidy checks OK")
