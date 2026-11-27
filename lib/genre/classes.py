"""Genre classes, tiers, name normalisation and training exclusions. Single source of truth (docs/handoff_genre.md, sections 2, 3 and 5.1).

Playlist names must match Rekordbox exactly. Counts are from the user's screenshot of 2026-11-24 and only used for the provisional tiers;
the final tier of a class is decided by out-of-fold precision (T11)."""

import re

# playlist name -> track count (screenshot) ; Riddim / Tearout from the user's message
PLAYLIST_COUNTS = {
    "Riddim": 1342,
    "Tearout": 150,
    "Liquid Riddim": 102,
    "DnB": 75,
    "Liquid Dnb/Jungle": 57,
    "2-Step": 44,
    "140": 42,
    "White Girl Music": 43,
    "UKG (4x4 only)": 38,
    "Jungle": 28,
    "Techno": 16,
    "Future Riddim": 13,
    "Baile Funk": 11,  # wip10: counts of the user's corrected labels.json (2026-11-25)
    "Silly Riddim": 8,
    "Skillex Type Beat": 8,
    "House": 6,
    "UK Bassline": 5,
    "Breaks": 4,
    "Melodic Dubstep": 3,
    "OG Dubstep": 3,
    "Deep Dubstep": 3,
}
# Playlists that only get their name written into the Genre field by main/other helpful tools/archive/fill_genre_field.py. NEVER predicted, not classes (user's hand-picked list, wip23).
EXTRA_GENRE_PLAYLISTS = ("Midtempo", "Trap", "Trance", "Grime Acapellas", "Pop Acapellas", "Meme Songs", "Sound Effects")
AUTO_MINIMUM_TRACKS = 30  # >= : auto-capable
SUGGEST_MINIMUM_TRACKS = 10  # >= : suggest-only (always review); below: not predicted (decision D5)
OTHER = "Other"  # pooled negative class for foreign genres (decision D6)

# ONLY playlists in PLAYLIST_COUNTS can ever be classes (whitelist). Every other playlist of the library (set preparation, favourites, utility, ...) is ignored.
OTHER_POOL_CANDIDATES = ("House", "Breaks", "UK Bassline")

# the nine flags the cue models were trained with (lib/cues/drop_features.py: GENRE_PLAYLIST_NAMES)
CUE_MODEL_GENRE_FLAGS = ["Riddim", "Tearout", "DnB", "2-Step", "UKG (4x4 only)", "140", "Jungle", "Liquid Riddim", "Dubstep"]

# tracks excluded from training and CV scoring (decision D4). Key = normalise_track_key(artist, title)
EXCLUDED_TRACKS_TEXT = (("Tesseracts & Big Block Dubs", "Bass Symptom (Tesseracts & Big Block Dubs Remix) (1B Qn)"),)  # DnB -> riddim transition track, mainly riddim


def normalise_track_key(artist, title):
    """Same key as dev/model_training/beatgrid/genre_map.py: 'artist - title', lowercased, single spaces."""
    return re.sub(r"\s+", " ", "%s - %s" % ((artist or "").strip(), (title or "").strip())).strip().lower()


def _title_part(key):
    return key.split(" - ", 1)[1] if " - " in key else key


EXCLUDED_TITLE_KEYS = {_title_part(normalise_track_key(artist, title)) for artist, title in EXCLUDED_TRACKS_TEXT}


def is_excluded(artist, title):
    """Excluded if the full key matches or just the title does (artist tags of remixes differ between files). Extend with track IDs when the list grows."""
    key = normalise_track_key(artist, title)
    return key in {normalise_track_key(a, t) for a, t in EXCLUDED_TRACKS_TEXT} or _title_part(key) in EXCLUDED_TITLE_KEYS


def tier_of(playlist_name, track_count=None):
    count = PLAYLIST_COUNTS.get(playlist_name, 0) if track_count is None else track_count
    if count >= AUTO_MINIMUM_TRACKS:
        return "auto"
    if count >= SUGGEST_MINIMUM_TRACKS:
        return "suggest"
    return "none"


def cue_model_flags(predicted_classes):
    """Map predicted genre classes onto the 9 cue-model flags. Dubstep := Riddim or Tearout (decision D2). Liquid Dnb/Jungle counts as DnB (as in genre_map.py)."""
    names = set(predicted_classes)
    if "Liquid Dnb/Jungle" in names:
        names.add("DnB")
    if names & {"Riddim", "Tearout"}:
        names.add("Dubstep")
    return [name for name in CUE_MODEL_GENRE_FLAGS if name in names]


def training_labels(playlist_genres, trained_classes):
    """Labels of a track restricted to the trained classes (playlists are used as they are: NO implied labels, decision D15 was dropped).
    A track with only untrained (tiny) playlists becomes OTHER if every such playlist is a pool candidate (D6), else None (skip it)."""
    labels = [name for name in sorted(set(playlist_genres)) if name in trained_classes]
    if labels:
        return labels
    return [OTHER] if playlist_genres and all(name in OTHER_POOL_CANDIDATES for name in playlist_genres) else None


# wip10: label exceptions for TRAINING / CV only (the user keeps these in the playlist on purpose; the sound does not belong to that class).
# Key = normalised title part (see EXCLUDED_TITLE_KEYS), value = genres to REMOVE from the training labels.
TRAINING_LABEL_DROPS = {
    _title_part(normalise_track_key("Nelly Furtado", "Promiscuous (w/Serpents)")): ("Riddim",),  # in Riddim only as a reminder for the Serpents double; it is White Girl Music
}


def apply_label_overrides(tracks):
    """Return the label list with TRAINING_LABEL_DROPS applied (copies, input untouched). Use in every training / CV script."""
    result = []
    for track in tracks:
        drops = TRAINING_LABEL_DROPS.get(_title_part(normalise_track_key(track.get("artist"), track.get("title"))))
        if drops:
            track = dict(track, genres=[g for g in track["genres"] if g not in drops])
        result.append(track)
    return result
