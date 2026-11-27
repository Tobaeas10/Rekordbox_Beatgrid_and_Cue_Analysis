"""Section 1 of the restructuring: builds dj_library_analysis/ (+ m4a project) from the old flat bundle.
Re-runnable. SRC = old bundle dir, UP = folder with the m4a project files, DST = output."""
import ast
import re
import shutil
import sys
from pathlib import Path

SRC = Path('/home/claude/work/llm_beatgrid_bundle_v6')
UP = Path('/mnt/user-data/uploads')
DST = Path('/home/claude/dj_library_analysis')
M4A = Path('/home/claude/m4a_converter')
if DST.exists():
    shutil.rmtree(DST)
if M4A.exists():
    shutil.rmtree(M4A)


def rd(p):
    return Path(p).read_text(encoding='utf-8').replace('\r\n', '\n')


def wr(rel, text, base=DST):
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8', newline='\n')


def cp(src, rel, base=DST):
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, p)


def rep(text, old, new, count=1):
    assert old in text, f'missing: {old[:70]!r}'
    return text.replace(old, new) if count == 0 else text.replace(old, new, count)


def rx(text, pat, new, flags=re.M, must=True):
    out, n = re.subn(pat, new, text, flags=flags)
    assert n or not must, f'no match: {pat[:70]}'
    return out


# ---------------------------------------------------------------- AST helpers
def _ranges(src, names=None, guard=False):
    tree = ast.parse(src)
    out = []
    for n in tree.body:
        nm = getattr(n, 'name', None)
        is_guard = isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and 'main' in ast.dump(n.test)
        if (names is not None and nm in names) or (guard and is_guard):
            start = min([n.lineno] + [d.lineno for d in getattr(n, 'decorator_list', [])])
            out.append((start, n.end_lineno))
    return out


def extract(src, names, guard=False):
    lines = src.split('\n')
    return '\n\n\n'.join('\n'.join(lines[a - 1:b]) for a, b in _ranges(src, set(names), guard)) + '\n'


def remove(src, names, guard=False):
    lines = src.split('\n')
    for a, b in sorted(_ranges(src, set(names), guard), reverse=True):
        del lines[a - 1:b]
    return re.sub(r'\n{4,}', '\n\n\n', '\n'.join(lines))


def toplevel_names(src):
    out = []
    for n in ast.parse(src).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.append(n.name)
        elif isinstance(n, ast.Assign):
            out += [t.id for t in n.targets if isinstance(t, ast.Name)]
    return out


# ---------------------------------------------------------------- import rewriting
MODMAP = {
    'beatgrid': ('lib.beatgrid', 'tempo_detection'), 'pipeline': ('lib.beatgrid', 'grid_pipeline'),
    'ranker': ('lib.beatgrid', 'rankers'), 'advanced': ('lib.beatgrid', 'advanced_fine_adjust'),
    'track_job': ('lib.beatgrid', 'track_job'), 'write_grid': ('lib.beatgrid', 'grid_writer'),
    'review': ('lib.beatgrid', 'review_flags'), 'anlz_grid': ('lib.rekordbox', 'anlz_files'),
    'feat': ('lib', 'audio_features'), 'featx': ('lib', 'audio_features'),
    'bandx': ('lib', 'audio_features'), 'bg_ui': ('lib', 'progress_table'),
    'phrase_predict': ('lib.cues', 'cue_predictor'), 'cue_rules': ('lib.cues', 'cue_rules'),
    'fetch_examples': ('lib.rekordbox', 'ground_truth'), 'rb_wav_to_m4a': ('lib.rekordbox', 'database'),
    'snap_cues_to_grid': ('lib.rekordbox', 'cue_snapping'), 'export_cues': ('lib.cues', 'cue_export'),
    'phrase_run': ('main', 'predict_cues'), 'bg_run': ('main', 'predict_beatgrids'),
}
MODMAP_FROM = {'rb_wav_to_m4a': 'lib.rekordbox.database', 'fetch_examples': 'lib.rekordbox.ground_truth',
               'snap_cues_to_grid': 'lib.rekordbox.cue_snapping'}


def fix_imports(text, extra=None):
    mm = dict(MODMAP)
    mm.update(extra or {})

    def one(m):
        ind, body = m.group(1), m.group(2)
        body, _, cm = body.partition('#')
        outs = []
        for part in body.split(','):
            part = part.strip()
            if not part:
                continue
            name, _, alias = part.partition(' as ')
            name, alias = name.strip(), alias.strip()
            if name in mm:
                pkg, mod = mm[name]
                outs.append(f'{ind}from {pkg} import {mod}' + (f' as {alias}' if alias else f' as {name}' if mod != name else ''))
            else:
                outs.append(f'{ind}import {part}')
        return '\n'.join(outs)
    text = re.sub(r'^([ \t]*)import ([^\n]+)$', one, text, flags=re.M)

    def frm(m):
        return f'{m.group(1)}from {MODMAP_FROM[m.group(2)]} import'
    text = re.sub(r'^([ \t]*)from (rb_wav_to_m4a|fetch_examples|snap_cues_to_grid) import', frm, text, flags=re.M)
    # specific from-imports of moved modules
    for old, new in (('from feats6 import', 'from lib.cues.drop_features import'),
                     ('from predict_fakeout_end import', 'from lib.cues.fakeout_predictor import'),
                     ('from cue_rules import', 'from lib.cues.cue_rules import'),
                     ('from fkfeats import', 'from lib.cues.fakeout_predictor import')):
        text = text.replace(old, new)
    return text


def paths_hdr(text, bootstrap=True):
    """Replace the HERE/sys.path lines by the bootstrap + paths import (entry scripts and tools)."""
    text = rx(text, r'^sys\.path\.insert\(0, str\(HERE\)\)[^\n]*\n', '', must=False)
    hdr = ('import _bootstrap  # noqa: F401  (puts the project root on sys.path)\n' if bootstrap else '') + 'from lib import paths\n'
    text = rx(text, r'^HERE = Path\(__file__\)\.resolve\(\)\.parent\n', hdr + 'HERE = Path(__file__).resolve().parent\n')
    text = rx(text, r'HERE / [\'"]\.env[\'"]', 'paths.ENV_FILE', must=False)
    return text


def drop_unused_here(text):
    if len(re.findall(r'\bHERE\b', text)) == 1:
        text = rx(text, r'^HERE = Path\(__file__\)\.resolve\(\)\.parent\n', '')
    return text


MODEL_RENAMES = {'phase_model.json': 'grid_phase_model.json', 'fine_model.json': 'fine_adjust_model.json', 'fine_adv_model.json': 'advanced_fine_adjust_model.json', 'fine_adv_db_model.json': 'advanced_downbeat_model.json'}


def model_paths(text, sub):
    text = rx(text, r"os\.path\.join\(os\.path\.dirname\(os\.path\.abspath\(__file__\)\), '([^']+\.json)'\)",
              rf"str(paths.MODELS_{sub} / '\1')", must=False)
    for o, n in MODEL_RENAMES.items():
        text = text.replace(f"/ '{o}'", f"/ '{n}'")
    return text


def add_paths_import(text):
    m = re.search(r'^(import [^\n]+|from [^\n]+ import [^\n]+)\n', text, flags=re.M)
    return text[:m.start()] + 'from lib import paths\n' + text[m.start():] if 'import paths' not in text else text


BOOT = '''"""Puts the project root (the folder that contains lib/) on sys.path so every script can `import lib...`.
Each entry script starts with `import _bootstrap`. Identical copies live in main/ and dev/tools/."""
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
ROOT = next(p for p in (_here, *_here.parents) if (p / 'lib').is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
'''

# ================================================================ lib/common
wr('lib/__init__.py', '')
for pkg in ('rekordbox', 'beatgrid', 'cues'):
    wr(f'lib/{pkg}/__init__.py', '')
wr('lib/paths.py', '''"""Single source of truth for every path in the project and for reading the .env file.
Layout (project root = the folder containing lib/):
  data/.env, data/models/{beatgrid,cues}, data/state, data/backups, data/cache   = needed to run
  logs/   = reports written by the daily scripts       debug/ = generated analysis output (git-ignored)"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
ENV_FILE = DATA / '.env'
MODELS_BEATGRID = DATA / 'models' / 'beatgrid'
MODELS_CUES = DATA / 'models' / 'cues'
STATE_DIR = DATA / 'state'
BACKUPS = DATA / 'backups'
CACHE = DATA / 'cache'
LOGS = ROOT / 'logs'
DEBUG = ROOT / 'debug'
for _d in (STATE_DIR, BACKUPS, CACHE, LOGS, DEBUG):
    _d.mkdir(parents=True, exist_ok=True)


def load_env(path=None):
    """KEY=VALUE pairs of the .env (default data/.env); a sibling file named `_env` only fills missing keys."""
    path = Path(path) if path else ENV_FILE
    cfg = {}
    for p in (path, path.with_name('_env')):
        if p.exists():
            for line in p.read_text(encoding='utf-8').splitlines():
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    cfg.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return cfg
''')
wr('main/_bootstrap.py', BOOT)
wr('dev/tools/_bootstrap.py', BOOT)
wr('lib/progress_table.py', rd(SRC / 'bg_ui.py'))

# ================================================================ lib/rekordbox
rb = rd(UP / 'rb_wav_to_m4a.py')
fe = rd(SRC / 'fetch_examples.py')
pl_block = re.search(r'^try:\n    from pyrekordbox\.masterdb import DjmdPlaylist.*?from pyrekordbox\.db6\.tables import DjmdPlaylist, DjmdSongPlaylist\n', fe, flags=re.M | re.S).group(0)
rb_imp = re.search(r'^# ---- pyrekordbox imports.*?^import struct\n', rb, flags=re.M | re.S).group(0)
wr('lib/rekordbox/database.py', '''"""Rekordbox master.db access and track lookup helpers (copied unchanged from the m4a converter project's
rb_wav_to_m4a.py and from the ground-truth exporter; the m4a project keeps its own copy)."""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

''' + rb_imp.replace('import struct\n', '') + '\n' + pl_block + '''
EXPECTED_PRIMING = 2112          # samples added by Apple AAC (qaac)
FT_WAV, FT_M4A = 11, 4           # djmdContent.FileType codes
ANLZ_EXTS = ("DAT", "EXT", "2EX")
NONE_LOOP = (None, -1, 0xFFFFFFFF)


''' + extract(rb, ['run', 'ffprobe', 'audio_stream', 'parse_smpb', 'frame_of', 'open_db', 'share_dir_of', 'anlz_files', 'rekordbox_running'])
   + '\n\n' + extract(fe, ['norm_path', 'artist_of', 'find_by_path', 'find_by_text', 'playlist_rows']))

anlz = rd(SRC / 'anlz_grid.py')
ce = extract(rb, ['cue_entries'])
wr('lib/rekordbox/anlz_files.py', anlz.rstrip('\n') + '\n\n\n' + ce)

snap = rd(UP / 'snap_cues_to_grid.py')
snap_fn = extract(snap, ['beats_from_dat', 'snap', 'snap_anlz']).replace('rb.iter_tags', 'anlz.iter_tags').replace('rb.cue_entries', 'anlz.cue_entries')
wr('lib/rekordbox/cue_snapping.py', '''"""Snap cues/loop ends to the beat grid (logic of snap_cues_to_grid.py). Pure functions on beat times and raw ANLZ bytes."""
import bisect
import struct

from lib.rekordbox import anlz_files as anlz
from lib.rekordbox.database import ContentCue, DjmdContent, DjmdCue  # noqa: F401  (re-exported for bg_run)


''' + snap_fn)

bg = rd(SRC / 'bg_run.py')
wr('lib/rekordbox/track_selection.py', '''"""Track selection shared by the beatgrid and cue scripts (added-since, id/range/playlist/name filters)."""
from datetime import datetime, timedelta

''' + extract(bg, ['added_at', 'select', 'describe']))

gt = fe
gt = remove(gt, ['norm_path', 'artist_of', 'find_by_path', 'find_by_text', 'playlist_rows', 'load_env', 'main'], guard=True)
gt = rx(gt, r'^HERE = Path.*?^from rb_wav_to_m4a import[^\n]*\n', '', flags=re.M | re.S, must=False)
gt = gt.replace(pl_block, '')
gt = rx(gt, r'^import rb_wav_to_m4a as rb[^\n]*\n', '', must=False)
gt = rx(gt, r'^HERE = [^\n]*\n', '', must=False)
gt = rx(gt, r'^sys\.path\.insert[^\n]*\n', '', must=False)
gt = rx(gt, r'^from rb_wav_to_m4a import[^\n]*\n', '', must=False)
gt = rep(gt, 'from types import SimpleNamespace\n', '''from types import SimpleNamespace

from lib.paths import load_env  # noqa: F401  (re-exported)
from lib.rekordbox import database as rb
from lib.rekordbox.database import (DjmdContent, DjmdCue, DjmdPlaylist, DjmdSongPlaylist, artist_of,  # noqa: F401
                                    find_by_path, find_by_text, norm_path, playlist_rows)
''')
wr('lib/rekordbox/ground_truth.py', gt)
fe_main = extract(fe, ['main'], guard=False) + '\n\nif __name__ == "__main__":\n    main()\n'
fe_main = rep(fe_main, 'load_env(HERE / ".env")', 'load_env(paths.ENV_FILE)')
names = [n for n in toplevel_names(gt) if n not in ('HERE',)]
tool = ('"""Exports example tracks (audio + stored grid + cues) with ground truth for development. See ground_truth.py for the helpers."""\n'
        'import _bootstrap  # noqa: F401\nimport argparse\nimport json\nimport random\nimport re\nimport sys\nimport time\nfrom pathlib import Path\nfrom types import SimpleNamespace\n\n'
        'from lib import paths\nfrom lib.paths import load_env\nfrom lib.rekordbox import database as rb\n'
        'from lib.rekordbox.database import DjmdContent, DjmdCue, DjmdPlaylist, DjmdSongPlaylist, artist_of, find_by_path, find_by_text, norm_path, playlist_rows\n'
        'from lib.rekordbox.ground_truth import (' + ', '.join(n for n in names if n not in ('load_env',)) + ')\n\n\n' + fe_main)
wr('dev/tools/export_ground_truth_examples.py', fix_imports(tool))

# ================================================================ lib/audio_features
bx = rd(SRC / 'bandx.py')
bx_lib = remove(bx, ['job', 'main'], guard=True)
bx_lib = rx(bx_lib, r'^HERE = [^\n]*\n', '', must=False)
bx_lib = rx(bx_lib, r'^sys\.path\.insert[^\n]*\n', '', must=False)
wr('_tmp/band_energies.py', fix_imports(bx_lib), DST)
bx_main = extract(bx, ['job', 'main'], guard=True) + '\n\nif __name__ == "__main__":\n    main()\n'
bx_main = rep(bx_main, "HERE / '.env'", 'paths.ENV_FILE')
wr('dev/tools/extract_band_features.py', fix_imports(
    '"""Per-8th-note 10-band features for the whole library (training data for the cue models). Needs the slim beat-feature pickle and cues.jsonl."""\n'
    'import _bootstrap  # noqa: F401\nimport argparse\nimport gzip\nimport json\nimport os\nimport pickle\nimport time\nfrom pathlib import Path\n\nimport numpy as np\n\n'
    'from lib import paths\nfrom lib.audio_features import compute_band_energies\n\n\n' + bx_main))


def merge_modules(doc, parts):
    """Merge modules into one: hoist top-level imports, drop unused ones, assert no name collisions."""
    imps, bodies, seen = [], [], {}
    for title, src in parts:
        tree = ast.parse(src)
        lines = src.split('\n')
        kill = []
        for n in tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for al in n.names:
                    imps.append((n, al))
                kill.append((n.lineno, n.end_lineno))
        for lo, hi in sorted(kill, reverse=True):
            del lines[lo - 1:hi]
        body = '\n'.join(lines)
        body = re.sub(r'^"""(.*?)"""\n', '', body, count=1, flags=re.S)
        for nm in toplevel_names(body):
            assert nm not in seen, f'name collision {nm}: {title} vs {seen[nm]}'
            seen[nm] = title
        bodies.append(f'# ---------------------------------------------------------------- {title}\n' + body.strip('\n'))
    text = '\n\n\n'.join(bodies)
    plain, frm = [], {}
    for n, al in imps:
        name = (al.asname or al.name).split('.')[0]
        if not re.search(rf'\b{re.escape(name)}\b', text):
            continue
        item = al.name + (f' as {al.asname}' if al.asname else '')
        if isinstance(n, ast.Import):
            if f'import {item}' not in plain:
                plain.append(f'import {item}')
        else:
            mod = f'{"." * n.level}{n.module}'
            if item not in frm.setdefault(mod, []):
                frm[mod].append(item)
    out = plain + [f'from {m} import {", ".join(v)}' for m, v in frm.items()]
    std = sorted(l for l in out if not re.match(r'(import|from) (numpy|scipy|lib)', l))
    third = sorted(l for l in out if re.match(r'(import|from) (numpy|scipy)', l)) + sorted(l for l in out if l.startswith('from lib'))
    return doc + '\n' + '\n'.join(std) + '\n\n' + '\n'.join(third) + '\n\n\n' + text + '\n'


parts = [('band energies (10 bands per 8th note, input of the cue models)', rd(DST / '_tmp' / 'band_energies.py')),
         ('beat energies and raw-audio research features', re.sub(r'\bBANDS\b', 'BEAT_ENERGY_BANDS', fix_imports(rd(SRC / 'featx.py'))).replace('def compute(', 'def compute_beat_features(')),
         ('100 Hz band envelopes', re.sub(r'\bBANDS\b', 'ENVELOPE_BANDS', fix_imports(rd(SRC / 'feat.py'))).replace('def compute(', 'def compute_band_envelopes('))]
shutil.rmtree(DST / '_tmp')
wr('lib/audio_features.py', merge_modules('"""Audio feature extraction: per-8th band energies (bandx), per-beat energies / raw-audio features (featx), 100 Hz band envelopes (feat)."""', parts))

# ================================================================ lib/beatgrid
for old, new in (('beatgrid', 'tempo_detection'), ('pipeline', 'grid_pipeline'), ('ranker', 'rankers'),
                 ('advanced', 'advanced_fine_adjust'), ('track_job', 'track_job'), ('write_grid', 'grid_writer'),
                 ('review', 'review_flags')):
    t = fix_imports(rd(SRC / f'{old}.py')).replace('featx.compute(', 'featx.compute_beat_features(').replace('feat.compute(', 'feat.compute_band_envelopes(')
    t = rx(t, r'^HERE = Path\(__file__\)\.resolve\(\)\.parent\n', '', must=False)
    t = rx(t, r'^sys\.path\.insert\(0, str\(HERE\)\)\n', '', must=False)
    if "__file__)), '" in t:
        t = add_paths_import(model_paths(t, 'BEATGRID'))
    wr(f'lib/beatgrid/{new}.py', t)

# ================================================================ lib/cues
ph = SRC / 'dev' / 'phrasing'
pp = rd(ph / 'phrase_predict.py')
pp = rep(pp, "HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))\n", 'from lib import paths\n')
pp = rep(pp, "(('s', 'c6_model_start.pkl'), ('e', 'c6_model_end.pkl')): _M[k] = pickle.load(open(os.path.join(HERE, 'models', f), 'rb'))",
         "(('s', 'drop_start_model.pkl'), ('e', 'drop_end_model.pkl')): _M[k] = pickle.load(open(paths.MODELS_CUES / f, 'rb'))")
pp = pp.replace('Models: models/c6_model_start.pkl, c6_model_end.pkl (cand6), models/fk_model.pkl (fakeout end).', 'Models: data/models/cues/drop_start_model.pkl, drop_end_model.pkl (cand6), fakeout_end_model.pkl.')
pp = rep(pp, 'import os, pickle, sys\n', 'import pickle\n')
wr('lib/cues/cue_predictor.py', fix_imports(pp))
wr('lib/cues/cue_rules.py', rd(ph / 'cue_rules.py'))

fkf = rd(ph / 'fkfeats.py')
fkp = rd(ph / 'predict_fakeout_end.py')
fkp = rx(fkp, r'^from fkfeats import fakeout_candidate_features\n', '')
fkp = rep(fkp, "os.path.join(os.path.dirname(os.path.abspath(__file__)),'models','fk_model.pkl')", "paths.MODELS_CUES / 'fakeout_end_model.pkl'")
fkp = rx(fkp, r'^"""[^\n]*\n.*?"""\n', '', flags=re.M | re.S, must=False)
fkp = rx(fkp, r'^import os,pickle,numpy as np\n', 'import pickle\n')
wr('lib/cues/fakeout_predictor.py', '"""Fakeout-end predictor (fk_model: HGB over per-beat features of the first 104 beats of a drop). predict_fakeout_end(t, drop_bar) -> (bar or None, prob)."""\n'
   'import numpy as np\n\nfrom lib import paths\n\n' + rx(fkf, r'^import numpy as np\n', '', must=False) + '\n' + fkp)

bf, bnd, f6, bars = (rd(ph / f'{n}.py') for n in ('beatfeats', 'bandfeats', 'feats6', 'bars'))
f6 = rx(f6, r'^exec\(open.*?\n', '')
f6 = rx(f6, r'^from beatfeats import[^\n]*\n', '')
f6 = rx(f6, r'^from bandfeats import[^\n]*\n', '')
f6 = rx(f6, r'^import numpy as np\n', '')
f6_doc = re.match(r'"""(.*?)"""\n', f6, flags=re.S).group(0)
f6 = f6[len(f6_doc):]
wr('lib/cues/drop_features.py', f6_doc.replace('cdec6.decode()', 'cue_predictor.decode()').replace('models/c6_model_start.pkl + c6_model_end.pkl', 'drop_start_model.pkl + drop_end_model.pkl')
   + 'import numpy as np\n\n\n# ---- per-beat features (beatfeats.py)\n' + rx(bf, r'^import numpy as np\n', '', must=False)
   + '\n\n# ---- per-8th-note band features (bandfeats.py)\n' + rx(bnd, r'^import numpy as np\n', '', must=False)
   + '\n\n# ---- per-bar features (from bars.py)\n' + extract(bars, ['drop_ends', 'barfeat']) + '\n\n# ---- track features (feats6.py)\n' + f6)

ec = rd(SRC / 'export_cues.py')
ec_lib = remove(ec, ['main'], guard=True)
ec_lib = rx(ec_lib, r'^HERE = [^\n]*\n', '', must=False)
ec_lib = rx(ec_lib, r'^sys\.path\.insert[^\n]*\n', '', must=False)
ec_lib = rx(ec_lib, r'^OUT = [^\n]*\n', '', must=False)
wr('lib/cues/cue_export.py', fix_imports(ec_lib))
names = [n for n in toplevel_names(ec_lib) if n not in ('HERE', 'OUT')]
ec_main = extract(ec, ['main'], guard=False) + '\n\nif __name__ == "__main__":\n    main()\n'
ec_main = rep(ec_main, 'HERE / ".env"', 'paths.ENV_FILE')
wr('dev/tools/export_cues_for_training.py', fix_imports(
    '"""Exports every track\'s hot/memory cues relative to its stored grid (cues.jsonl, training labels for the cue models)."""\n'
    'import _bootstrap  # noqa: F401\nimport argparse\nimport json\nimport sys\nimport time\nfrom collections import Counter\nfrom pathlib import Path\nfrom types import SimpleNamespace\n\n'
    'from lib import paths\nfrom lib.cues.cue_export import (' + ', '.join(names) + ')\n\nOUT = paths.DEBUG / "export_out"\n\n\n' + ec_main))

# ================================================================ main/ entry scripts
names_ui = {'bg_run.py': 'predict_beatgrids.py', 'phrase_run.py': 'predict_cues.py', 'run_all.py': 'predict_beatgrids_and_cues.py'}


def userfacing(t):
    for o, n in names_ui.items():
        t = t.replace(o, n)
    return t.replace('phrase_run', 'predict_cues').replace('bg_run', 'predict_beatgrids')


t = rd(SRC / 'bg_run.py')
t = rx(t, r'^HERE = Path\(__file__\)\.resolve\(\)\.parent\n', 'HERE = Path(__file__).resolve().parent\n')
t = paths_hdr(t)
t = rep(t, 'STATE = HERE / "bg_state.json"', 'STATE = paths.STATE_DIR / "beatgrid_analysis_state.json"')
t = rep(t, 'BACKUP = HERE / "bg_backups"  # safe to delete', 'BACKUP = paths.BACKUPS / "beatgrid"  # safe to delete')
t = rep(t, 'PENDING = HERE / "bg_pending_bpm.json"', 'PENDING = paths.STATE_DIR / "pending_bpm.json"')
t = rep(t, 'PENDING_REVIEW = HERE / "bg_pending_review.json"', 'PENDING_REVIEW = paths.STATE_DIR / "pending_review.json"')
t = rep(t, 'CACHE = HERE / "bg_cache"', 'CACHE = paths.CACHE / "beatgrid"')
t = remove(t, ['added_at', 'select', 'describe'])
t = rep(t, 'import time\n', 'import time\n', 1) if 'import time\n' in t else t
t = fix_imports(t)
t = rx(t, r'^(from lib import paths\n)', r'\1from lib.rekordbox.track_selection import added_at, describe, select\n')
t = drop_unused_here(t)
wr('main/predict_beatgrids.py', userfacing(t))

t = rd(SRC / 'phrase_run.py')
t = paths_hdr(t)
t = rep(t, "OUT = HERE / 'phrase_out'; BACKUP = HERE / 'phrase_backups'; KEEP_BACKUPS = 5", "OUT = paths.LOGS / 'cues'; BACKUP = paths.BACKUPS / 'cues'; KEEP_BACKUPS = 5")
t = rep(t, "STATE = HERE / 'phrase_state.json'; BGSTATE = HERE / 'bg_state.json'", "STATE = paths.STATE_DIR / 'cue_analysis_state.json'; BEATGRID_STATE = paths.STATE_DIR / 'beatgrid_analysis_state.json'")
t = rep(t, ', phrase_predict as PP, bg_run', ', phrase_predict as PP')
t = t.replace('BGSTATE', 'BEATGRID_STATE')
t = fix_imports(t)
t = rep(t, 'bg_run.select', 'track_selection.select').replace('bg_run.describe', 'track_selection.describe')
i = t.rindex('cue_predictor as PP\n'); t = t[:i] + 'cue_predictor as PP\n    from lib.rekordbox import track_selection\n' + t[i + len('cue_predictor as PP\n'):]
t = drop_unused_here(t)
wr('main/predict_cues.py', userfacing(t))

t = rd(SRC / 'run_all.py')
t = rep(t, 'HERE = Path(__file__).resolve().parent\n', 'import _bootstrap  # noqa: F401\nHERE = Path(__file__).resolve().parent\n')
t = rep(t, "    sys.path.insert(0, str(HERE))\n    import phrase_run\n", "    import predict_cues\n")
t = t.replace('phrase_run.main', 'predict_cues.main')
wr('main/predict_beatgrids_and_cues.py', userfacing(t))

# populate_env (analysis project: no qaac)
ap = rd(UP / 'auto_populate_env.py')
ap = remove(ap, ['qaac_works', 'search_dirs', 'walk_for_qaac', 'find_qaac'])
ap = rx(ap, r'^QAAC_NAMES = [^\n]*\n', '')
i, j = ap.index('    # --- QAAC'), ap.index('    # --- tools on PATH')
ap = ap[:i] + ap[j:]
ap = rep(ap, 'REQUIRED = ("RB_DB", "RB_KEY", "QAAC")', 'REQUIRED = ("RB_DB", "RB_KEY")')
ap = re.sub(r'^DEFAULTS = \[.*?^\]\n', 'DEFAULTS = []\n', ap, flags=re.M | re.S)
ap = rx(ap, r'^  QAAC .*\n', '', must=False)
ap = rep(ap, 'HERE = Path(__file__).resolve().parent\nENV_PATH = HERE / ".env"\nTEMPLATE_PATH = HERE / "_env"\n',
         'import _bootstrap  # noqa: F401\nfrom lib import paths\n\nENV_PATH = paths.ENV_FILE\nTEMPLATE_PATH = paths.DATA / "_env"\n')
ap = rx(ap, r'^import subprocess\n', '')
ap = rx(ap, r'^  QAAC +path of qaac64\.exe[^\n]*\n[^\n]*\n', '', must=False)
ap = ap.replace('rb_wav_to_m4a.py', 'lib/rekordbox/database.py').replace('run_migration.py', 'predict_beatgrids.py').replace('auto_populate_env.py', 'populate_env.py')
ap = ap.replace('find the paths/key the migration scripts need', 'find the Rekordbox paths/key the analysis scripts need')
ap = rx(ap, r'^  QAAC[^\n]*\n[^\n]*\n', '', must=False)
ap = ap.replace('RB_DB, RB_KEY, QAAC and ffmpeg/ffprobe', 'RB_DB, RB_KEY and ffmpeg/ffprobe').replace('Settings for run_migration', 'Settings')
wr('main/populate_env.py', ap)

# ================================================================ tools + archive + remaining dev
le = rd(SRC / 'local_eval.py')
le = paths_hdr(le)
le = rep(le, 'OUT = HERE / "eval_out"', 'OUT = paths.DEBUG / "eval_out"')
le = drop_unused_here(fix_imports(le))
wr('dev/tools/evaluate_beatgrid_on_library.py', le)
cp(SRC / 'slim_featx.py', 'dev/tools/slim_beat_feature_export.py')
wo = rd(SRC / 'wave_offset.py')
wo = rx(wo, r'^sys\.path\.insert\(0, str\(Path\(__file__\)\.resolve\(\)\.parent\)\)\n', 'import _bootstrap  # noqa: F401\n')
wr('dev/tools/measure_timeline_offset.py', fix_imports(wo))
for f in ('kick_sweep.py', 'snare_kick.py', 'downbeat_lab.py'):
    cp(SRC / f, f'dev/archive/{f}')

# old dev tree (unsorted, regrouped in section 2): everything except phrasing production modules / models
LEG = DST / 'dev' / '_legacy_unsorted'
shutil.copytree(SRC / 'dev', LEG, ignore=shutil.ignore_patterns('__pycache__', 'HANDOFF_full_pre_s17.md', 'models'))
for f in ('phrase_predict', 'cue_rules', 'predict_fakeout_end', 'fkfeats', 'feats6', 'beatfeats', 'bandfeats'):
    (LEG / 'phrasing' / f'{f}.py').unlink()          # now in lib/cues (bars.py/cdec6.py stay: training/eval only)
shutil.move(str(LEG / 'phrasing' / 'RUN_ON_PC.md'), str(LEG / 'phrasing' / 'RUN_ON_PC.md'))

# ================================================================ data
for f in ('phase_model.json', 'fine_model.json', 'downbeat_model.json', 'fine_adv_model.json', 'fine_adv_db_model.json'):
    cp(SRC / f, f'data/models/beatgrid/{MODEL_RENAMES.get(f, f)}')
for o, n in (('c6_model_start.pkl', 'drop_start_model.pkl'), ('c6_model_end.pkl', 'drop_end_model.pkl'), ('fk_model.pkl', 'fakeout_end_model.pkl')):
    cp(ph / 'models' / o, f'data/models/cues/{n}')
cp(SRC / '.env', 'data/.env')
for d in ('state', 'backups', 'cache'):
    wr(f'data/{d}/.gitkeep', '')
wr('logs/.gitkeep', '')
wr('debug/.gitkeep', '')

# ================================================================ docs
cp(SRC / 'HANDOFF.md', 'docs/handoff_beatgrid.md')
cp(SRC / 'PHRASING_HANDOFF.md', 'docs/handoff_cues.md')
cp(SRC / 'dev' / 'HANDOFF_full_pre_s17.md', 'docs/handoff_beatgrid_full_pre_s17.md')
wr('.gitignore', 'data/.env\ndata/state/\ndata/backups/\ndata/cache/\nlogs/\ndebug/\n__pycache__/\n*.pyc\n.idea/\n')

# ================================================================ m4a project (logic untouched, files renamed)
ren = {'rb_wav_to_m4a.py': 'convert_library_to_m4a.py', 'run_migration.py': 'run_m4a_conversion.py', 'auto_populate_env.py': 'populate_env.py',
       'snap_cues_to_grid.py': 'snap_cues_to_grid.py'}
for old, new in ren.items():
    t = rd(UP / old)
    t = t.replace('rb_wav_to_m4a', 'convert_library_to_m4a').replace('run_migration', 'run_m4a_conversion').replace('auto_populate_env', 'populate_env')
    wr(new, t, M4A)
wr('.gitignore', '.env\nwork/\n__pycache__/\n.idea/\n', M4A)
print('built', DST)

# ================================================================ docstring cleanups, README, rename map, handoff
def fixdoc(rel, pairs):
    p = DST / rel
    t = p.read_text(encoding='utf-8')
    for a, b in pairs:
        t = t.replace(a, b)
    p.write_text(t, encoding='utf-8', newline='\n')


fixdoc('lib/progress_table.py', [('bg_run.py', 'predict_beatgrids.py')])
fixdoc('lib/beatgrid/grid_writer.py', [('write_grid.py', 'grid_writer.py'), ('fetch_examples', 'export_ground_truth_examples')])
fixdoc('lib/cues/cue_export.py', [('local_eval.py', 'evaluate_beatgrid_on_library.py'), ('Needs rb_wav_to_m4a.py and fetch_examples.py next to it.', 'Library module of dev/tools/export_cues_for_training.py.')])
fixdoc('lib/rekordbox/cue_snapping.py', [('re-exported for bg_run', 're-exported for predict_beatgrids')])
fixdoc('lib/rekordbox/ground_truth.py', [('fetch_examples.py - ', 'ground_truth.py (was fetch_examples.py; CLI now dev/tools/export_ground_truth_examples.py) - ')])
fixdoc('main/predict_beatgrids.py', [('bg_state.json', 'data/state/beatgrid_analysis_state.json')])
fixdoc('main/predict_cues.py', [('bg_state.json', 'data/state/beatgrid_analysis_state.json'), ('phrase_state.json', 'data/state/cue_analysis_state.json')])

wr('README.md', '''# dj_library_analysis
Beat grid + cue analysis for a Rekordbox library (replaces Rekordbox's grid analysis, predicts drop/fakeout cues).
Read `docs/handoff_beatgrid.md` and `docs/handoff_cues.md` for the project history (old file names: `docs/rename_map.md`).

## Layout
- `main/` scripts you run: `populate_env.py`, `predict_beatgrids.py`, `predict_cues.py`, `predict_beatgrids_and_cues.py` (both steps).
  Run from the project root or from PyCharm: `python main/predict_beatgrids.py --help`. Each script starts with `import _bootstrap`, which puts the root on `sys.path`.
- `lib/` all importable code: `paths.py`, `progress_table.py`, `audio_features.py`, and the packages `rekordbox` (db access, ANLZ bytes, cue snapping, track selection, ground truth),
  `beatgrid` (detection pipeline, learned rankers, review flags, grid writer), `cues` (drop/fakeout predictors, cue rules).
- `data/` runtime data: `.env`, `models/{beatgrid,cues}`, `state/`, `backups/`, `cache/`. `logs/` reports. `debug/` generated analysis output.
- `dev/tools/` export/evaluation scripts you run for development, `dev/archive/` not used any more (you decide), `dev/_legacy_unsorted/` old dev tree, being regrouped.

## Setup
`pip install numpy scipy scikit-learn pyrekordbox sqlcipher3-wheels` (sklearn only for training / loading the cue models), ffmpeg + ffprobe on PATH, then `python main/populate_env.py`.

## Migrating state from the old flat layout
Copy `bg_state.json` -> `data/state/beatgrid_analysis_state.json`, `phrase_state.json` -> `data/state/cue_analysis_state.json`, `bg_pending_*.json` -> `data/state/pending_*.json`.
Without that every track counts as not analysed yet.
''')

RENAME = [
    ('bg_run.py', 'main/predict_beatgrids.py'), ('phrase_run.py', 'main/predict_cues.py'), ('run_all.py', 'main/predict_beatgrids_and_cues.py'),
    ('auto_populate_env.py (analysis copy)', 'main/populate_env.py (no qaac)'),
    ('.env', 'data/.env'), ('bg_ui.py', 'lib/progress_table.py'),
    ('rb_wav_to_m4a.py (helpers: open_db, anlz_files, frame_of, ...)', 'lib/rekordbox/database.py'),
    ('fetch_examples.py (artist_of, find_by_*, playlist_rows, norm_path)', 'lib/rekordbox/database.py'),
    ('fetch_examples.py (rest)', 'lib/rekordbox/ground_truth.py; CLI main -> dev/tools/export_ground_truth_examples.py'),
    ('anlz_grid.py + rb_wav_to_m4a.cue_entries', 'lib/rekordbox/anlz_files.py'),
    ('snap_cues_to_grid.py (snap, snap_anlz, beats_from_dat)', 'lib/rekordbox/cue_snapping.py'),
    ('bg_run.py (added_at, select, describe)', 'lib/rekordbox/track_selection.py'),
    ('beatgrid.py', 'lib/beatgrid/tempo_detection.py'), ('pipeline.py', 'lib/beatgrid/grid_pipeline.py'), ('ranker.py', 'lib/beatgrid/rankers.py'),
    ('advanced.py', 'lib/beatgrid/advanced_fine_adjust.py'), ('track_job.py', 'lib/beatgrid/track_job.py'),
    ('write_grid.py', 'lib/beatgrid/grid_writer.py'), ('review.py', 'lib/beatgrid/review_flags.py'),
    ('feat.py + featx.py + bandx.py (lib part)', 'lib/audio_features.py'),
    ('bandx.py (job, main)', 'dev/tools/extract_band_features.py'),
    ('dev/phrasing/phrase_predict.py', 'lib/cues/cue_predictor.py'), ('dev/phrasing/cue_rules.py', 'lib/cues/cue_rules.py'),
    ('dev/phrasing/fkfeats.py + predict_fakeout_end.py', 'lib/cues/fakeout_predictor.py'),
    ('dev/phrasing/feats6.py + beatfeats.py + bandfeats.py + bars.py (barfeat, drop_ends)', 'lib/cues/drop_features.py'),
    ('export_cues.py (lib part)', 'lib/cues/cue_export.py'), ('export_cues.py (main)', 'dev/tools/export_cues_for_training.py'),
    ('local_eval.py', 'dev/tools/evaluate_beatgrid_on_library.py'), ('slim_featx.py', 'dev/tools/slim_beat_feature_export.py'),
    ('wave_offset.py', 'dev/tools/measure_timeline_offset.py'),
    ('kick_sweep.py, snare_kick.py, downbeat_lab.py', 'dev/archive/'),
    ('phase_model.json / fine_model.json / downbeat_model.json / fine_adv_model.json / fine_adv_db_model.json', 'data/models/beatgrid/ grid_phase_model.json / fine_adjust_model.json / downbeat_model.json / advanced_fine_adjust_model.json / advanced_downbeat_model.json'),
    ('dev/phrasing/models/c6_model_start.pkl', 'data/models/cues/drop_start_model.pkl'), ('.../c6_model_end.pkl', 'data/models/cues/drop_end_model.pkl'),
    ('.../fk_model.pkl', 'data/models/cues/fakeout_end_model.pkl'),
    ('HANDOFF.md / PHRASING_HANDOFF.md / dev/HANDOFF_full_pre_s17.md', 'docs/handoff_beatgrid.md / handoff_cues.md / handoff_beatgrid_full_pre_s17.md'),
    ('everything else in dev/ (session*, phrasing training scripts, replay*, ...)', 'dev/_legacy_unsorted/ (same relative paths) until section 2'),
    ('state: bg_state.json / phrase_state.json / bg_pending_*.json', 'data/state/beatgrid_analysis_state.json / cue_analysis_state.json / pending_*.json'),
    ('bg_backups/ / phrase_backups/ / bg_cache/ / phrase_out/', 'data/backups/beatgrid/ / data/backups/cues/ / data/cache/beatgrid/ / logs/cues/'),
    ('eval_out/ / export_out/', 'debug/eval_out/ / debug/export_out/'),
    ('M4A project: rb_wav_to_m4a.py / run_migration.py / auto_populate_env.py / snap_cues_to_grid.py', 'm4a_converter/convert_library_to_m4a.py / run_m4a_conversion.py / populate_env.py / snap_cues_to_grid.py'),
]
wr('docs/rename_map.md', '# Rename map (old flat bundle -> new layout)\n\n| old | new |\n|---|---|\n' + '\n'.join(f'| `{a}` | `{b}` |' for a, b in RENAME) + '\n')
