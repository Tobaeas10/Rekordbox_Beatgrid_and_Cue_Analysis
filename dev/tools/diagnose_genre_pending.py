"""Read-only: why is a pending genre-review track not being filed? Lists every pending track with: exists in master.db?, review playlist membership,
current Comment tag and what sync() would decide. Writes nothing. Usage: python dev/tools/diagnose_genre_pending.py [--database-path P] [--encryption-key K]"""

import _bootstrap, argparse
from lib import paths
from lib.genre import review as R, review_db
from lib.rekordbox import ground_truth, database as rekordbox_database

ap = argparse.ArgumentParser()
ap.add_argument("--database-path")
ap.add_argument("--encryption-key")
a = ap.parse_args()
env = ground_truth.load_env(paths.ENV_FILE)
path, key = a.database_path or env.get("REKORDBOX_DATABASE_PATH"), a.encryption_key or env.get("REKORDBOX_ENCRYPTION_KEY", "")
db = rekordbox_database.open_database(path, key)
ad = review_db.RekordboxAdapter(db)
pending = review_db.load_pending()
members = {n: ad.playlist_members(n) for n in R.REVIEW_PLAYLISTS.values()}
print("review playlists:", {n: ("MISSING" if m is None else len(m)) for n, m in members.items()}, "| pending:", len(pending))
for tid, info in pending.items():
    if not ad.exists(tid):
        print(f"  {tid:>12}  TRACK NOT IN master.db  ({info.get('name')})  -> sync drops it")
        continue
    where = [n for n, m in members.items() if m and tid in m]
    status, final, note = R.decide_sync(info["predicted"], ad.get_field(tid, info["field"]), bool(where))
    print(f"  {tid:>12}  {status:<9} in={where or '-'}  {info.get('name')}  {note}")
db.close()
