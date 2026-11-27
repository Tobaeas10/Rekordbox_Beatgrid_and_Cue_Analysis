# Development notes (for the author and for whoever, human or LLM, continues the project)

The user-facing manual is `../README.md`. This file is the entry point for development: what the project is, the state of each part, how a run works, how to work on it, what is open, and where everything lives. Details, evidence and "do not retry" results are in the handoffs in `docs/` (git-ignored, they live on the author's machine).

**Contents:** [The project](#the-project-in-short) · [State of each part](#state-of-each-part-2026-11-27) · [How a run works](#how-a-run-works) · [LLM instructions](#instructions-for-an-llm-that-continues-this-project) · [Conventions](#the-users-coding-conventions-do-not-ask-again) · [Open and next](#open-and-next) · [Repository map](#repository-map)

## The project in short
A tool that does the preparation work Rekordbox does badly or not at all, for newly imported tracks of a bass-music DJ library (riddim, tearout, DnB, UKG, 140, ...). After Rekordbox's own analysis it
1. **replaces the beat grid** (tempo, beat positions, which beat is "1"),
2. optionally **predicts the genre** and files the track into the author's playlists, with a review step for doubtful tracks (personal, off for everyone else),
3. **sets hot cues and memory cues** at drops and fakeouts in the author's cue system,

and writes everything into Rekordbox (`master.db` and the ANLZ files), with backups. The models are small, learned from the author's hand-corrected library, and run on a laptop CPU. Windows with Rekordbox 7 and Python 3.14 is the tested platform; the code is public on GitHub, the genre model and `docs/` are not.

## State of each part (2026-11-27)
| Part | State | Quality (out-of-fold / holdout, the author's library) | Code | Handoff |
|---|---|---|---|---|
| Beat grid | done, in daily use | holdout 96/99 right (basic mode); 6.7% of 1755 library tracks wrong before the later fixes and advanced models (together expected to remove ~1%); ~30% flagged for review | `lib/beatgrid/` | `handoff_beatgrid.md` |
| Cues | done, in daily use | 1559 tracks: drop 1 start 94.2% (target 95%), start+end 88.5%, hot cues A-D all right 93.9%, memory cues 84% recall / 91% precision | `lib/cues/` | `handoff_cues.md` |
| Genre | done, in daily use (personal) | AP: Riddim .99, DnB .99, Liquid Dnb/Jungle .95, Tearout .79, Liquid Riddim .57; wrong class added to 1.1% of tracks; review ~31% out-of-fold, the user reports ~17% in practice | `lib/genre/` | `handoff_genre.md` |
| Library tidy | done (runs inside the genre step) | - | `lib/rekordbox/library_tidy.py` | `handoff_genre.md` 5.8 |
| Combined run, review waiting, speed | done; last measured ~52 s per song per worker, optimised since, not re-measured | - | `main/run_prediction_pipeline.py`, `lib/adaptive_workers.py` | `handoff_genre.md` 5.4, 10.3 |
| SETUP, ffmpeg, launchers | done; macOS never tested | - | `lib/setup_install.py`, `lib/populate_env.py` | `handoff_setup.md` |
| Small tools (kill samples, snap cues) | done; kill-samples paths on macOS unknown | - | `main/other helpful tools/` | `handoff_other_tools.md` |
| Rating prediction, Riddim-flow prediction | **not started** | - | - | - |
| Repository cleanup (2026-11) | done | verified offline only | - | `restructuring_handoff.md`, `rename_map.md` |

**Not yet confirmed on the real machine since the 2026-11 cleanup:** nothing moved, renamed or rewritten in it has run against a real Rekordbox library or real audio. The author still has to re-run SETUP (the old shortcuts point at removed files) and do one real `run_prediction_pipeline.py` run.

## How a run works
`python main/run_prediction_pipeline.py` (shortcut "Prediction Pipeline"), default selection: tracks added in the last 8 hours (`--since-hours`, `--from/--to`, `--playlist`, `--names`, `--force`, `--dry-run`); `--no-grid`, `--no-genre`, `--no-cues` switch single tasks off.

Without a genre profile (public users) one run does both steps per song in one table (`grid_prediction.run_with_cues`):
**grid** (wait for Rekordbox's ANLZ files -> detect -> write `PQTZ` in the `.DAT`) -> **cues** (features on that grid -> drop and fakeout models -> cue rules) -> one `master.db` commit per song (BPM, cue snapping, cues, review playlist).

With a genre profile (`data/models/genre/local/`, `GENRE_PREDICTION` not off) it runs in three steps, because the cue models use the genre playlists as features:
**1 grids** (`grid_prediction.run_as_first_step`) -> **2 genre** (`genre_prediction.main`: first files the tracks whose review is finished, then predicts, writes the Genre field and playlists, tidies the library) -> **3 cues** (`cue_prediction.main`, skipping tracks that wait for review) -> **wait for the review** (polls every 15 s, Ctrl+C stops) -> cues for the reviewed tracks.

Grid-only, genre-only and cues-only runs are thin wrappers in `main/other helpful tools/`. Add `--timing` to `run_prediction_pipeline.py` for per-phase timings (`logs/timing/`). Rekordbox may stay open; it shows changes after a restart.

What the steps share: song selection and database/option helpers (`lib/rekordbox/track_selection.py`, `database.py`: credentials, backup, commit while Rekordbox runs), worker control (`lib/adaptive_workers.py`; the user keeps the PC in use), live table and console output (`lib/progress_table.py`, `lib/console.py`), a decode cache that lives only during a three-step run (`lib/derived_cache.py`).

**Safety rules of the product:** `master.db` is backed up before writing (newest 5 per area), the grid step copies a track's `ANLZ0000.DAT` once before first changing it, cues the user set himself are never overwritten (only the tool's own, tracked by id), tracks with several tempo sections get no cues.

## Instructions for an LLM that continues this project
**Read first:** this file, then the handoff of the area you work on. `docs/rename_map.md` maps old names to new ones. The author switches LLM accounts often: **the repository is the only memory.** Write every decision, preference and fact he states into the handoff or this file.

**Tokens are limited.** Every chat has a small budget; he starts a fresh chat (and uploads the latest zip) when it is used up, so assume you can be cut off at any time.
- *Save routine (after every finished step, more often the longer the chat gets):* (1) update the relevant handoff so the next LLM can continue without you (done, open, NOT tested); (2) leave out every `__pycache__`; (3) bundle the repo as a cumulative `*_wipNN.zip` (paths relative to the repo root; restructuring work: `repo_cleanup_partN_wipNN.zip`, a FULL copy, without the three `... before adding WIP6-12` duplicates in `debug/genre_training/`); (4) hand it to him as a file. Cumulative means each zip holds everything changed since the baseline he last applied, never only the last step. He replaces his old repo with it. `data/` contents are never part of a zip.
- Keep working after a save without asking. Report when a large task is finished, short and casual; say what was NOT tested.
- Do not narrate small steps. Grep before reading large files.

**Verify before you trust, verify after you change.**
- Uploads have lagged behind handoff notes before (code of two sessions was missing while its notes were there). Diff the files before trusting a note.
- Moves, renames and reformatting must not change behaviour: `python dev/tests/refactor_verification/run_verification.py OLD_TREE NEW_TREE` (compile, undefined names, import of every lib module, module attributes, changed strings/attributes/keywords, alpha-equivalence). It only *imports* `lib/`: check imports of scripts in `main/` and `dev/` too (two broken ones slipped through once). `black -l 400 -t py312` is AST-safe.
- Gotchas: bulk renames can hit f-string format specs and strftime strings; cache/pickle/JSON/state KEYS (`BE`, `nk`, `secs`, `dur`, ...) and model files must never be renamed; never run anything that deletes `debug/` on the tree you are about to zip.
- Offline checks: `python dev/tests/check_*.py` from the repo root (`check_anlz_roundtrip` and `check_phase_by_band` need real files). The sandbox usually lacks `pyrekordbox`/`sqlalchemy`: for changes to the run logic, a throwaway fake of `pyrekordbox.masterdb` plus stubbed audio analysis lets old and new code run end to end and be compared (console output, database writes, state files). Always say that no real `master.db`, audio or run was tested.
- Never change prediction results for speed unless verified identical on the ground-truth examples (`dev/tools/export_ground_truth_examples.py`, 15 tracks) or within the margin of error. Method that works: record a function's arguments in a real run, replay old and new code on them.
- Optimisations must reduce total CPU work, never add threads: the author uses the PC while it runs (~90% CPU).
- Model numbers: only cross-validated or holdout numbers count; rules tuned on fewer than ~50 tracks overfit.

**The author.** Casual, short replies, wants numbers, hates confident wrong output. Ask early when musical judgement is needed. Give full commands for anything he runs.

## The user's coding conventions (do not ask again)
- Explicit, long names; no abbreviations anywhere (files, functions, variables, constants, flags, comments). Models to copy: `lib/cues/cue_predictor.py`, `lib/beatgrid/review_flags.py` (module docstring lists the public functions; constants carry a comment).
- Double quotes, one statement per line (`black -l 400`). Comments strictly functional.
- No subfolder for 4 or fewer files (exception: `dev/archive/`). No many tiny scripts; merging is fine.
- Cache/pickle/JSON/state keys and file formats stay as they are (rebuilding is expensive). CLI flags and `.env` keys may be renamed freely.
- Python 3.14, every script runs from the project root, Windows is the tested platform.

## Open and next

### Next two big features (after the cleanup)
1. **Rating prediction.**
2. **Riddim-flow prediction.**

Their exact definitions (what is predicted, from which labels in Rekordbox) still have to be written down with the author: start with a spec in a new `docs/handoff_<name>.md`. Both are personal like the genre step: off without a locally trained model, model files in `data/models/<name>/local/` (git-ignored), same pattern as `lib/genre/profile.py` (profile + models + `*_enabled()` switch in `data/.env`), documented in README section 9. Reusable: `lib/genre/features.py` and the export / extraction / cross-validation / threshold scripts of the genre work.

### Open items per area (details in the handoffs)
- **Confirm the cleanup** on the real machine (SETUP, one `run_prediction_pipeline.py` run).
- Cues: raise drop 1 from 94.2% to 95%; end of drop 1 on "after-drop" tracks; long fakeouts and drop 2.
- Beat grid: 16th/32nd-note offsets on some tearout tracks (unsolved); gradual tempo changes not modelled; `fix_whole_ratio` never checked on real audio.
- Genre: generic trainer for other users (T19, probably never needed). Moving the personal constants (`PLAYLIST_COUNTS`, `EXCLUDED_TRACKS_TEXT`, `DEFAULT_DISJOINT`, `CUE_MODEL_GENRE_FLAGS`) into the profile is the main part of it.
- New and untested on a real library (wip10): the `--no-grid` / `--no-genre` task flags of the pipeline.
- Setup: macOS untested, no ffmpeg auto-download there; "is Rekordbox running?" works on Windows only.
- Code, optional: `grid_prediction._run` is one long function (split only together with a real test run); folding the identical `dev/**/_bootstrap.py` copies was judged not worth it.

## Repository map
```
README.md, LICENSE, requirements.txt, SETUP (Windows).bat, SETUP (MacOS).command   user-facing; SETUP installs Python 3.14 if needed, .venv, ffmpeg, writes data/.env
main/            scripts the user runs
  run_prediction_pipeline.py       the one entry point: grid -> (genre) -> cues
  other helpful tools/   predict_beatgrids_only.py, predict_cues_only.py, predict_genres_only.py, snap_cues_to_grid.py,
                         kill_rekordbox_samples.py; archive/ = tidy_library.py, fill_genre_field.py (personal)
lib/             all importable code
  paths.py (every path, state files, .env), console.py, progress_table.py, adaptive_workers.py, interactive_selection.py, exit_pause.py,
  ffmpeg_tools.py, populate_env.py, setup_install.py, derived_cache.py, timing_log.py
  audio_features.py   band energies, 1 ms band envelopes, per-beat features (shared by cues and genre)
  beatgrid/   grid_prediction.py (the run), tempo_detection.py (kicks, snares, BPM scan), grid_pipeline.py (sections, phase, downbeat, build),
              rankers.py, advanced_fine_adjust.py, review_flags.py, grid_writer.py, track_job.py
  cues/       cue_prediction.py (the run), cue_predictor.py, drop_features.py, fakeout_predictor.py, cue_rules.py, cue_export.py
  genre/      genre_prediction.py (run + review), classes.py (personal constants), features.py, loudness.py, texture.py, tonal.py,
              predictor.py, profile.py, review.py, review_db.py
  rekordbox/  database.py (master.db), anlz_files.py (ANLZ bytes), cue_snapping.py, track_selection.py, ground_truth.py,
              install_locations.py, library_tidy.py
dev/             development only; nothing here is needed to run the analysis
  tools/             exports and measurements: library evaluation, ground truth examples, cue and genre label/feature export, single-track grid writer,
                     diagnose_genre_pending
  model_training/    beatgrid/ (build rows, cross-validate, train), cues/ (README_training.md is the recipe), genre/ (CV, thresholds, build_local_profile.py)
  evaluation/        replay the pipeline from cached events, compare with ground truth, measure review flags
  tests/             check_*.py offline checks; refactor_verification/
  experiments/, diagnostics/    research scripts and plots
  archive/           superseded code, not expected to run (see its README.md)
docs/            handoffs and history (git-ignored)
debug/           generated dev data (git-ignored): genre_training/ (labels, features), cue_training/, work/ (new models before copying), eval and event caches
logs/            reports of runs (git-ignored): cues/, genre/ (feedback and predictions), timing/
data/            runtime data (git-ignored except models), see below
```

### data/
```
.env                 REKORDBOX_DATABASE_PATH, REKORDBOX_ENCRYPTION_KEY, FFMPEG_PATH, FFPROBE_PATH, REKORDBOX_INSTALL_PATH, optional:
                     GENRE_PREDICTION (auto/on/off), CUE_SNAP_MARGIN_MS, BEATGRID_ANALYSIS_MODE (auto/basic/advanced), BEATGRID_* tuning
backups/             {beatgrid,cues,genre,snap}: copies of master.db / ANLZ files made before writing
cache/               beatgrid/ (per-track detection events); derived/ (decoded audio and envelopes, cleared after a run)
models/beatgrid      grid_phase_model, fine_adjust_model, downbeat_model, advanced_* (json, numpy only at run time)
models/cues          drop_start_model, drop_end_model, fakeout_end_model (pickle; scikit-learn pinned in requirements.txt)
models/genre/local   profile.json + models.joblib: PERSONAL; its presence switches the genre step on
state/               beatgrid_analysis_state.json, genre_state.json, cue_analysis_state.json (done tracks; cue ids written by the tool),
                     genre_pending.json (waiting for review), pending_bpm.json, pending_review.json (retried next run)
```
`data/models/{beatgrid,cues}` is pushed to GitHub and ships to everyone.
