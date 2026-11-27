"""Computes the genre features (lib/genre/features.py) for every labelled track and bundles them for upload (docs/handoff_genre.md section 7).
Needs debug/genre_training/labels.json (dev/tools/export_genre_labels.py) and the Rekordbox database (stored grids). Rekordbox should be closed. Resumable: one cache file per track in
debug/genre_training/features/<id>.pkl; a track is recomputed only if its cache is missing, failed before, older than FEATURE_VERSIONS, or --force is given.
Usage:  python dev/tools/extract_genre_features.py [--parallel-workers N] [--limit N] [--force] [--bundle-only]
Output: debug/genre_training/genre_features.pkl.gz  (dict track id -> feature dict) and extraction_errors.txt. Upload labels.json + genre_features.pkl.gz + extraction_errors.txt."""

import _bootstrap
import argparse
import gzip
import json
import os
import pickle
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

from lib import paths

OUT = paths.GENRE_TRAINING
CACHE = OUT / "features"


def cache_is_current(cache_path):
    from lib.genre import features

    if not cache_path.exists():
        return False
    try:
        with open(cache_path, "rb") as cache_file:
            entry = pickle.load(cache_file)
    except Exception:
        return False
    return entry.get("error") is None and (entry.get("features") or {}).get("versions") == features.FEATURE_VERSIONS  # failed tracks are retried on the next run


def process_job(job):
    """Runs in a worker process. Returns (track id, error or None); the result is written to the cache file here (small, avoids sending big objects back)."""
    from lib.genre import features

    track_id = job["id"]
    start = time.time()
    try:
        extracted, error = features.extract_track_features(job["path"], job["beats"])
    except Exception as exception:
        extracted, error = None, "exception: " + repr(exception)[:200] + " | " + traceback.format_exc().splitlines()[-3][:200]
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / ("%s.pkl" % track_id), "wb") as cache_file:
        pickle.dump(dict(id=track_id, features=extracted, error=error, seconds=time.time() - start), cache_file)
    return track_id, error


def run_jobs(jobs, workers):
    done = 0
    failures = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_job, job): job for job in jobs}
        for future in as_completed(futures):
            track_id, error = future.result()
            done += 1
            if error:
                failures.append((track_id, futures[future]["name"], error))
            if done % 10 == 0 or done == len(jobs):
                elapsed = time.time() - start
                print("[%d/%d] %.0f s elapsed, about %.0f s left, %d failed" % (done, len(jobs), elapsed, elapsed / done * (len(jobs) - done), len(failures)), flush=True)
    return failures


def build_jobs(labels, limit):
    from lib.rekordbox import ground_truth
    from lib.rekordbox import database as rekordbox_database

    environment = ground_truth.load_env(paths.ENV_FILE)
    database_path, key = environment.get("REKORDBOX_DATABASE_PATH"), environment.get("REKORDBOX_ENCRYPTION_KEY", "")
    if not database_path:
        sys.exit("REKORDBOX_DATABASE_PATH missing in data/.env")
    database = rekordbox_database.open_database(database_path, key)
    share = rekordbox_database.share_directory_of(database, SimpleNamespace(share_directory=None, database_path=database_path))
    wanted = {row["id"]: row for row in labels if not row["excluded"]}
    jobs = []
    problems = []
    for content in database.query(rekordbox_database.DjmdContent).all():
        row = wanted.get(str(content.ID))
        if row is None or content.rb_local_deleted:
            continue
        name = "%s - %s" % (row["artist"], row["title"])
        try:
            files = rekordbox_database.anlz_files(share, content)
            if "DAT" not in files:
                problems.append((row["id"], name, "no ANLZ DAT file"))
                continue
            beats = ground_truth.read_pqtz(files["DAT"].read_bytes())
        except Exception as exception:
            problems.append((row["id"], name, "grid read failed: " + repr(exception)[:120]))
            continue
        if not Path(row["path"]).is_file():
            problems.append((row["id"], name, "audio file missing"))
            continue
        jobs.append(dict(id=row["id"], name=name, path=row["path"], beats=beats))
    jobs.sort(key=lambda job: job["id"])
    return (jobs[:limit] if limit else jobs), problems


def write_bundle(labels):
    bundle = {}
    errors = []
    for row in labels:
        cache_path = CACHE / ("%s.pkl" % row["id"])
        if row["excluded"] or not cache_path.exists():
            continue
        with open(cache_path, "rb") as cache_file:
            entry = pickle.load(cache_file)
        if entry.get("features") is not None:
            bundle[row["id"]] = entry["features"]
        else:
            errors.append("%s\t%s - %s\t%s" % (row["id"], row["artist"], row["title"], entry.get("error")))
    with gzip.open(OUT / "genre_features.pkl.gz", "wb") as bundle_file:
        pickle.dump(bundle, bundle_file)
    return bundle, errors


def main():
    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    argument_parser.add_argument("--parallel-workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    argument_parser.add_argument("--limit", type=int, default=0)
    argument_parser.add_argument("--force", action="store_true")
    argument_parser.add_argument("--bundle-only", action="store_true")
    arguments = argument_parser.parse_args()
    labels_path = OUT / "labels.json"
    if not labels_path.exists():
        sys.exit("run dev/tools/export_genre_labels.py first")
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    problems = []
    if not arguments.bundle_only:
        jobs, problems = build_jobs(labels, arguments.limit)
        todo = [job for job in jobs if arguments.force or not cache_is_current(CACHE / ("%s.pkl" % job["id"]))]
        print("%d labelled tracks, %d usable, %d to compute (%d cached), %d workers" % (len(labels), len(jobs), len(todo), len(jobs) - len(todo), arguments.parallel_workers), flush=True)
        if todo:
            problems += [(identifier, name, error) for identifier, name, error in run_jobs(todo, arguments.parallel_workers)]
    bundle, errors = write_bundle(labels)
    lines = ["%s\t%s\t%s" % problem for problem in problems] + errors
    (OUT / "extraction_errors.txt").write_text("\n".join(lines), encoding="utf-8")
    print("bundle: %d tracks with features -> %s ; %d tracks without (see extraction_errors.txt)" % (len(bundle), OUT / "genre_features.pkl.gz", len(lines)))


if __name__ == "__main__":
    main()
