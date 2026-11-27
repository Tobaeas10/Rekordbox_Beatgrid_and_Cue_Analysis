"""Genre review logic (pure functions, no DB access; the DB layer calls these). Spec: docs/handoff_genre.md section 5.6.
Flow: predict -> tier per track (auto / unsure / wrong) -> EVERY predicted track gets its playlist name(s) in the Rekordbox Genre field (wip22; before: a
' [predicted: A, B]' tag in the Comment, still read for old pending entries); auto tracks go to their playlists, the others into a review playlist.
The user fixes the Genre field and removes the track from the review playlist (or deletes the playlist). Next run: decide_sync_genre() per pending track -> final classes."""

import re
from lib.genre.classes import PLAYLIST_COUNTS, EXTRA_GENRE_PLAYLISTS

REVIEW_PLAYLISTS = {"unsure": "Genre: Unsure", "wrong": "Genre: Likely Wrong"}
TAG_RE = re.compile(r"\s*\[predicted:\s*([^\]]*)\]\s*$", re.IGNORECASE)  # [] not (): class names contain parentheses ("UKG (4x4 only)")
CLASSES = [c for c, n in PLAYLIST_COUNTS.items() if n >= 10]
NOTHING = "none"  # the user may type [predicted: none] = "this track belongs to none of my genre playlists"


def format_tag(classes):
    return " [predicted: %s]" % (", ".join(classes) if classes else NOTHING)


def add_tag(text, classes):
    return strip_tag(text or "") + format_tag(classes)


def strip_tag(text):
    return TAG_RE.sub("", text or "")


def read_tag(text):
    """-> raw list of tokens inside the tag, or None when the field has no tag."""
    match = TAG_RE.search(text or "")
    if match is None:
        return None
    return [token.strip() for token in match.group(1).split(",") if token.strip()]


KNOWN_NAMES = list(PLAYLIST_COUNTS) + [n for n in EXTRA_GENRE_PLAYLISTS if n not in PLAYLIST_COUNTS]  # every genre playlist the user can correct to (also small ones like Breaks)
FUZZY_CUTOFF, FUZZY_MARGIN = 0.75, 0.08  # a typo is accepted when it is clearly closest to ONE name


def _squash(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def resolve_names_detailed(tokens, names=None):
    """Typed names -> (classes, unknown_tokens, guesses). names defaults to KNOWN_NAMES (all genre playlists, not only the predicted classes: the user may
    correct a track to a small playlist like Breaks). Order of tries: exact (case-insensitive) -> unique prefix ('tear' = Tearout, 'liquid r' = Liquid Riddim)
    -> typo (difflib, 'braeks' = Breaks) only when ONE name is clearly the closest. Ambiguous or unknown tokens come back as unknown (never guessed).
    guesses = [(typed, name)] for the typo matches, so the caller can show them. 'none' resolves to no class."""
    import difflib

    names = list(KNOWN_NAMES if names is None else names)
    lower = {c.lower(): c for c in names}
    squashed = {_squash(c): c for c in names}
    found, unknown, guesses = [], [], []
    for token in tokens:
        key = token.lower().strip()
        if key == NOTHING:
            continue
        hit = None
        if key in lower:
            hit = lower[key]
        elif key and _squash(key) in squashed:
            hit = squashed[_squash(key)]
        else:
            prefix_matches = [c for lc, c in lower.items() if key and lc.startswith(key)]
            if len(prefix_matches) == 1:
                hit = prefix_matches[0]
            elif not prefix_matches and len(_squash(key)) >= 3:
                scored = sorted(((difflib.SequenceMatcher(None, _squash(key), _squash(c)).ratio(), c) for c in names), reverse=True)
                if scored and scored[0][0] >= FUZZY_CUTOFF and (len(scored) == 1 or scored[0][0] - scored[1][0] >= FUZZY_MARGIN):
                    hit = scored[0][1]
                    guesses.append((token, hit))
        if hit is None:
            unknown.append(token)
        elif hit not in found:
            found.append(hit)
    return found, unknown, guesses


def resolve_names(tokens, classes=None):
    """resolve_names_detailed without the guesses: (classes, unknown_tokens)."""
    found, unknown, _ = resolve_names_detailed(tokens, classes)
    return found, unknown


def decide_sync(predicted, field_text, still_in_review_playlist):
    """One pending track. predicted = classes the model wrote into the tag.
    Returns (status, final_classes, note):
      'waiting'   track still in a review playlist: user is not done (final_classes None)
      'confirmed' tag unchanged or removed -> prediction accepted
      'corrected' tag edited -> final = resolved names (feedback label)
      'invalid'   edited tag has unknown names -> stays pending (final None), note lists them
    Removing the whole tag counts as 'confirmed' (user just dragged it out)."""
    if still_in_review_playlist:
        return "waiting", None, ""
    tokens = read_tag(field_text)
    if tokens is None:
        return "confirmed", list(predicted), "tag removed"
    final, unknown, guesses = resolve_names_detailed(tokens)
    guess_note = "; ".join("'%s' read as %s" % pair for pair in guesses)
    if unknown:
        return "invalid", None, "unknown genre name(s): " + ", ".join(unknown)
    if sorted(final) == sorted(predicted):
        return "confirmed", list(predicted), guess_note
    return "corrected", final, guess_note


DEFAULT_DISJOINT = [("UKG (4x4 only)", "2-Step")]  # personal rule; the profile overrides it (kept for old profiles; allowed_pairs below already forbids it)
# User rule (wip19): a track is almost always in ONE genre playlist, so we predict ONE class by default. A second class is only added in the AUTO tier
# (both classes above their auto threshold = super sure) and only for these related pairs. Everything else (DnB x Jungle, UKG x anything, ...) stays single.
DEFAULT_ALLOWED_PAIRS = [("Riddim", "Tearout"), ("Liquid Dnb/Jungle", "Jungle"), ("Liquid Dnb/Jungle", "DnB"), ("Riddim", "Liquid Riddim")]  # last pair: 71% of Liquid Riddim is also in Riddim (overlap matrix), the user may remove it
DEFAULT_NEVER_SECONDARY = ["White Girl Music"]  # too rare as a second genre, never added to another class (and no class is added to it)


def limit_classes(ordered, allowed_pairs=DEFAULT_ALLOWED_PAIRS, never_secondary=DEFAULT_NEVER_SECONDARY):
    """ordered = classes best first. Keeps the best one, adds a further class only when its pair with EVERY kept class is allowed."""
    allowed = {frozenset(pair) for pair in allowed_pairs}
    kept = [ordered[0]]
    for c in ordered[1:]:
        if c in never_secondary or kept[0] in never_secondary:
            continue
        if all(frozenset((k, c)) in allowed for k in kept):
            kept.append(c)
    return kept


def tier_of(probs, thr_auto, thr_unsure, classes=CLASSES, disjoint=DEFAULT_DISJOINT, allowed_pairs=DEFAULT_ALLOWED_PAIRS, never_secondary=DEFAULT_NEVER_SECONDARY):
    """probs: per-class probability row. thr_auto[c] = threshold for the target precision (e.g. 98%); None = class is never auto.
    Returns (tier, suggested_classes, reason). Suggested classes are ONE class, except an auto result may hold an allowed related pair (limit_classes).
      auto   -> a class >= its thr_auto (best first; UKG/2-Step disjoint rule applied; then limit_classes)
      unsure -> no auto class but some class >= thr_unsure[c]: the best one only (alternatives are named in the reason)
      wrong  -> nothing reaches even thr_unsure: the model basically has no idea (suggestion = the top class only)"""
    order = sorted(range(len(classes)), key=lambda j: -probs[j])
    auto = [classes[j] for j in order if thr_auto.get(classes[j]) is not None and probs[j] >= thr_auto[classes[j]]]
    for group in disjoint:  # classes that exclude each other: keep only the highest scoring one
        present = [c for c in group if c in auto and c in classes]
        for loser in sorted(present, key=lambda c: -probs[classes.index(c)])[1:]:
            auto.remove(loser)
    if auto:
        return "auto", limit_classes(auto, allowed_pairs, never_secondary), ""
    maybe = [classes[j] for j in order if thr_unsure.get(classes[j]) is not None and probs[j] >= thr_unsure[classes[j]]]
    if maybe:
        also = ("; also possible: " + ", ".join(maybe[1:3])) if len(maybe) > 1 else ""
        return "unsure", maybe[:1], "best guess %s %.2f%s" % (maybe[0], probs[classes.index(maybe[0])], also)
    top = classes[order[0]]
    return "wrong", [top], "no class convincing (top %s %.2f)" % (top, probs[order[0]])


def genre_text(classes):
    """Text of the Rekordbox Genre field for a list of playlist names: canonical order (library order of PLAYLIST_COUNTS), so 'Riddim, Tearout' is always
    written the same way and Rekordbox does not collect 'Tearout, Riddim' as a second genre entry. Unknown names are appended in the given order."""
    order = list(PLAYLIST_COUNTS) + list(EXTRA_GENRE_PLAYLISTS)
    known = sorted((c for c in classes if c in order), key=order.index)
    return ", ".join(known + [c for c in classes if c not in order])


def decide_sync_genre(predicted, genre_field_text, still_in_review_playlist):
    """Like decide_sync, but the user's answer is the Genre field itself (comma separated playlist names; a unique prefix is enough).
    Returns (status, final_classes, note): 'waiting' | 'confirmed' (field unchanged or empty) | 'corrected' | 'invalid' (unknown names, stays pending)."""
    if still_in_review_playlist:
        return "waiting", None, ""
    tokens = [t.strip() for t in (genre_field_text or "").split(",") if t.strip()]
    if not tokens:
        return "confirmed", list(predicted), "genre field empty"
    final, unknown, guesses = resolve_names_detailed(tokens)
    guess_note = "; ".join("'%s' read as %s" % pair for pair in guesses)
    if unknown:
        return "invalid", None, "unknown genre name(s): " + ", ".join(unknown)
    if sorted(final) == sorted(predicted):
        return "confirmed", list(predicted), guess_note
    return "corrected", final, guess_note


def waiting_message(n_pending):
    return "Waiting for your genre review: %d track(s) in '%s' / '%s'. Check the Genre field (it holds the prediction), fix it if needed, then remove the " "track from the playlist (or delete the playlist). Their cues follow after that." % (n_pending, REVIEW_PLAYLISTS["unsure"], REVIEW_PLAYLISTS["wrong"])


def pick_threshold(scores, truth, precision, min_hits=5):
    """Lowest score threshold whose out-of-fold precision >= precision with >= min_hits tracks above it (same rule as the dry-run script);
    None when unreachable. scores/truth: numpy arrays of one class."""
    import numpy as np

    best = None
    for t in np.unique(np.round(scores, 3))[::-1]:
        hit = scores >= t
        if hit.sum() >= min_hits and truth[hit].mean() >= precision:
            best = t
        elif hit.sum() >= min_hits and best is not None and truth[hit].mean() < precision - 0.03:
            break
    return best
