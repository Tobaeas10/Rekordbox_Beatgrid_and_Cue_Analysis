"""Section 2 of the restructuring: regroup dev/_legacy_unsorted by topic, rewrite imports/paths, remove abbreviation aliases.
Input: unpacked dj_library_analysis_restructure_s1_v2.zip. Output tree: OUT. Re-runnable record (hardcoded sandbox paths)."""
import ast, re, shutil, sys
from pathlib import Path

SRC = Path('/home/claude/work/restructure')
OUT = Path('/home/claude/work/out')
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT)
PROJ = OUT / 'dj_library_analysis'
DEV = PROJ / 'dev'
LEG = DEV / '_legacy_unsorted'

# ---------------------------------------------------------------- moves: (old path in _legacy_unsorted, new path in dev/)
MB = 'model_training/beatgrid/'
MC = 'model_training/cues/'
MOVES = {
    # model training: beatgrid
    'session15/gm.py': MB + 'genre_map.py',
    'session15/metric.py': MB + 'track_metrics.py',
    'session13/folds.json': MB + 'phase_ranker_folds.json',
    'session13/phasedata.py': MB + 'build_phase_scope_and_candidates.py',
    'session13/phasedata2.py': MB + 'build_phase_candidate_dataset.py',
    'session13/phasecv2.py': MB + 'phase_ranker_cross_validation.py',
    'replay_base.py': MB + 'replay_before_refinement.py',
    'session15/alldata.py': MB + 'build_fine_and_downbeat_rows.py',
    'session15/finecv.py': MB + 'fine_adjust_cross_validation.py',
    'session15/dbcv2.py': MB + 'downbeat_cross_validation.py',
    'session15/train_final.py': MB + 'train_fine_adjust_and_downbeat_models.py',
    'session20/build.py': MB + 'build_advanced_fine_adjust_rows.py',
    'session20/cv.py': MB + 'advanced_fine_adjust_cross_validation.py',
    'session20/mlp3.py': MB + 'advanced_fine_adjust_mlp_cross_validation.py',
    'session20/train_adv.py': MB + 'train_advanced_fine_adjust_model.py',
    'session20/db_build2.py': MB + 'build_advanced_downbeat_rows.py',
    'session20/db_cv.py': MB + 'advanced_downbeat_cross_validation.py',
    'session20/db_cv2.py': MB + 'advanced_downbeat_blend_cross_validation.py',
    'session20/train_db.py': MB + 'train_advanced_downbeat_model.py',
    # model training: cues
    'phrasing/labels2.py': MC + 'cue_labels.py',
    'phrasing/build.py': MC + 'build_cue_dataset.py',
    'phrasing/bars.py': MC + 'extract_drop_bar_labels.py',
    'phrasing/cand6.py': MC + 'train_drop_candidate_models.py',
    'phrasing/cdec6.py': MC + 'drop_decoder_cross_validation.py',
    'phrasing/err6.py': MC + 'drop_decoder_error_report.py',
    'phrasing/e2e_eval.py': MC + 'cue_pipeline_end_to_end_evaluation.py',
    'phrasing/fk_cv.py': MC + 'fakeout_cross_validation.py',
    'phrasing/fk_eval.py': MC + 'fakeout_evaluation.py',
    'phrasing/fk_final.py': MC + 'train_fakeout_model.py',
    'phrasing/test_rules.py': MC + 'cue_rules_check.py',
    'phrasing/RUN_ON_PC.md': MC + 'README_training.md',
    # evaluation
    'replay.py': 'evaluation/replay_cached_events.py',
    'replay_new.py': 'evaluation/replay_full_pipeline.py',
    'compare_gt.py': 'evaluation/compare_against_ground_truth.py',
    'offline_all.py': 'evaluation/rerun_detection_on_cache.py',
    'session18/rq.py': 'evaluation/review_queue_measurement.py',
    'session18/gross.py': 'evaluation/gross_failure_flag_study.py',
    'anlz_real_check.py': 'evaluation/check_anlz_roundtrip.py',
    'phase_e2e.py': 'evaluation/print_final_anchors.py',
    # experiments (research probes, mostly negative results)
    'session18/barcons_probe.py': 'experiments/bar_consistency_kick_probe.py',
    'session18/kickgate_probe.py': 'experiments/kick_gate_probe.py',
    'session18/xfeat.py': 'experiments/clean_event_features.py',
    'session18/xcv.py': 'experiments/clean_event_features_cross_validation.py',
    'session18/xcv2.py': 'experiments/clean_event_features_cached_cross_validation.py',
    'session21/joint.py': 'experiments/kick_snare_joint_lock_probe.py',
    'session21/pbuild.py': 'experiments/periodicity_candidate_dataset.py',
    'session21/pcv.py': 'experiments/periodicity_candidate_cross_validation.py',
    'session21/sweep.py': 'experiments/kick_sweep_onset_probe.py',
    'session21/truth6.json': 'experiments/tearout_truth_anchors.json',
    'session15/diag.py': 'experiments/fine_adjust_error_diagnostics.py',
    'parity_study.py': 'experiments/lattice_parity_study.py',
    'parity_bass.py': 'experiments/bass_parity_study.py',
    # diagnostics (single-track inspection / plots)
    'event_residuals.py': 'diagnostics/print_event_residuals.py',
    'event_zoom.py': 'diagnostics/plot_event_zoom.py',
    'block_diag.py': 'diagnostics/print_block_scan.py',
    'phase_check.py': 'diagnostics/check_phase_by_band.py',
    'audio_fold.py': 'diagnostics/plot_audio_fold.py',
    'fold_test.py': 'diagnostics/fold_novelty_test.py',
    'nov.py': 'diagnostics/band_novelty_probe.py',
}
# work data of earlier sessions that is kept (regenerable intermediate)
DATA_MOVES = {'phrasing/fk_rows.pkl': ('debug/work/fakeout_rows.pkl')}

NOTES = {  # one-line descriptions for dev/archive/README.md
    'session13/classify.py': 'Early failure classification of an eval report (hardcoded upload path).',
    'session13/foldstat.py': 'Truth anchor/period per track from fold statistics (feeds modstat.py).',
    'session13/modstat.py': 'Mode statistics on the foldstat output (phase ranker exploration).',
    'session13/phasecv.py': 'First phase-ranker CV (superseded by phase_ranker_cross_validation.py).',
    'session13/replay_e2e.py': 'Copy of replay_e2e.py from the same session (duplicate).',
    'session13/phase_model_fold0.json': 'Phase model of CV fold 0 (CV artifact).',
    'session13/phase_model_fold1.json': 'Phase model of CV fold 1 (CV artifact).',
    'session13/phase_model_fold2.json': 'Phase model of CV fold 2 (CV artifact).',
    'session13/phase_model_fold3.json': 'Phase model of CV fold 3 (CV artifact).',
    'session13/phase_model_fold4.json': 'Phase model of CV fold 4 (CV artifact).',
    'session14/alldata.py': 'Older build of the fine/downbeat rows (superseded by the session 15 version).',
    'session14/db_data.py': 'Older downbeat row builder (superseded).',
    'session14/dbcv.py': 'Older downbeat CV (superseded by downbeat_cross_validation.py).',
    'session14/fine_data2.py': 'Older fine-adjust row builder (superseded).',
    'session14/gm.py': 'Older genre map (differs from the kept genre_map.py).',
    'session14/metric.py': 'Older track metric (differs from the kept track_metrics.py).',
    'session15/downbeat_model_old961.json': 'Downbeat model trained on the first 961 tracks only (used for the holdout comparison).',
    'session15/fine_model_old961.json': 'Fine-adjust model trained on the first 961 tracks only (used for the holdout comparison).',
    'replay_e2e.py': 'Older end-to-end replay (superseded by evaluation/replay_full_pipeline.py).',
    'replay_flagged.py': 'Replay of the removed phase_fix/snare_override path for flagged tracks.',
    'replay_override.py': 'Replay of the removed snare_override path (multiprocessing).',
    'downbeat_e2e.py': 'Old rule-based downbeat end-to-end check (hardcoded attachment path).',
    'downbeat_replay.py': 'Old rule-based downbeat replay (superseded by the learned model).',
    'snap_test.py': 'Test of the removed phase snapping.',
    'compare_gt_results.txt': 'Output of an old compare_against_ground_truth run.',
    'phrasing/experimental/cand7.py': 'Experimental variant 7 of the drop candidate trainer (not in production).',
    'phrasing/experimental/adfeats.py': 'Experimental after-drop features used only by cand7.py.',
}
EXTRA_ARCHIVE_NOTES = {
    'kick_sweep.py': 'Old research script: kick sweep detection (not referenced by the pipeline).',
    'snare_kick.py': 'Old research script: joint snare/kick lock (not referenced by the pipeline).',
    'downbeat_lab.py': 'Old research script: rule-based downbeat lab (superseded by the learned model).',
}

# ---------------------------------------------------------------- 1. archive everything not moved
(DEV / 'archive').mkdir(exist_ok=True)
moved = set(MOVES) | set(DATA_MOVES)
archived = {}
for f in sorted(LEG.rglob('*')):
    if not f.is_file():
        continue
    rel = f.relative_to(LEG).as_posix()
    if rel in moved:
        continue
    flat = rel.replace('/', '__') if '/' in rel else rel
    shutil.move(str(f), str(DEV / 'archive' / flat))
    archived[flat] = NOTES.get(rel, 'No description (not identified as part of a current workflow).')
for rel, new in MOVES.items():
    dst = DEV / new
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(LEG / rel), str(dst))
for rel, new in DATA_MOVES.items():
    dst = PROJ / new
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(LEG / rel), str(dst))
shutil.rmtree(LEG)
for f in (DEV / 'archive').glob('*'):
    pass
for k, v in EXTRA_ARCHIVE_NOTES.items():
    archived[k] = v

# ---------------------------------------------------------------- 2. paths.py additions
pp = PROJ / 'lib' / 'paths.py'
s = pp.read_text(encoding='utf-8')
s = s.replace("""for _d in (STATE_DIR, BACKUPS, CACHE, LOGS, DEBUG):""", """# input data of the dev scripts (user-provided or produced by tools; all git-ignored) and their intermediates
WORK = DEBUG / 'work'                        # intermediate datasets, CV outputs and newly trained models (copy to data/models by hand)
EVAL_REPORTS = DEBUG / 'eval_reports'        # eval_report*.json written by dev/tools/evaluate_beatgrid_on_library.py
EVENT_CACHES = DEBUG / 'event_caches'        # <set name>/<track id>.ff2.pkl event caches (sets: old961, new698, extra, all_songs)
BEAT_FEATURES = DEBUG / 'beat_features'      # per-track .npz written by evaluate_beatgrid_on_library.py --featx
GENRE_PLAYLISTS = DEBUG / 'genre_playlists'  # Rekordbox playlist exports (UTF-16 TSV, one file per genre)
CUE_TRAINING = DEBUG / 'cue_training'        # cues.jsonl, slimmed beat/band feature dumps for cue model training
for _d in (STATE_DIR, BACKUPS, CACHE, LOGS, DEBUG, WORK):""")
pp.write_text(s, encoding='utf-8')

# ---------------------------------------------------------------- 3. import rewriting
MODMAP = {  # old flat module -> new dotted module
    'pipeline': 'lib.beatgrid.grid_pipeline', 'beatgrid': 'lib.beatgrid.tempo_detection', 'ranker': 'lib.beatgrid.rankers',
    'advanced': 'lib.beatgrid.advanced_fine_adjust', 'track_job': 'lib.beatgrid.track_job', 'anlz_grid': 'lib.rekordbox.anlz_files',
    'gm': 'dev.model_training.beatgrid.genre_map', 'metric': 'dev.model_training.beatgrid.track_metrics',
    'replay': 'dev.evaluation.replay_cached_events', 'xfeat': 'dev.experiments.clean_event_features',
    'pbuild': 'dev.experiments.periodicity_candidate_dataset', 'labels2': 'dev.model_training.cues.cue_labels',
    'cdec6': 'dev.model_training.cues.drop_decoder_cross_validation', 'beatfeats': 'lib.cues.drop_features',
    'bandfeats': 'lib.cues.drop_features', 'fkfeats': 'lib.cues.fakeout_predictor', 'phrase_predict': 'lib.cues.cue_predictor',
    'cue_rules': 'lib.cues.cue_rules',
}
# alias -> readable name for aliases of already-new modules (key = full module path of the binding)
SHORT = {'B', 'P', 'TJ', 'W', 'RV', 'PP', 'EC', 'fe', 'rb', 'S', 'A', 'M', 'D', 'R', 'J', 'featx', 'bandx'}
PREFERRED = {'lib.rekordbox.database': 'rekordbox_database', 'pyrekordbox.masterdb.models': 'masterdb_models',
             'pyrekordbox.masterdb.database': 'masterdb_database'}
report = []


def offsets(b):
    o = [0]
    for ln in b.split(b'\n'):
        o.append(o[-1] + len(ln) + 1)
    return o


def paren_end(text, i):
    """index after the matching ')' for the '(' at text[i]"""
    d = 0
    for j in range(i, len(text)):
        if text[j] == '(':
            d += 1
        elif text[j] == ')':
            d -= 1
            if d == 0:
                return j + 1
    return len(text)


def strip_syspath(text):
    while True:
        m = re.search(r'sys\.path\.insert\(', text)
        if not m:
            return text
        e = paren_end(text, m.end() - 1)
        ls = text.rfind('\n', 0, m.start()) + 1
        le = text.find('\n', e)
        le = len(text) if le < 0 else le
        before, after = text[ls:m.start()], text[e:le]
        if before.strip() == '' and after.strip() in ('', ';'):
            text = text[:ls] + text[le + 1:]            # whole line
        else:
            text = text[:m.start()] + text[e:]
            text = re.sub(r';\s*(?=\n|$)', '', text[:ls] + text[ls:le] + text[le:], count=0) if False else text
            line_s = text.rfind('\n', 0, m.start()) + 1
            line_e = text.find('\n', line_s)
            line = text[line_s:line_e if line_e >= 0 else len(text)]
            line2 = re.sub(r';\s*;', ';', line).rstrip().rstrip(';').rstrip()
            line2 = re.sub(r'^(\s*);\s*', r'\1', line2)
            text = text[:line_s] + line2 + text[line_s + len(line):]


def rewrite(path, legacy=False):
    text = path.read_text(encoding='utf-8')
    text = strip_syspath(text)
    try:
        tree = ast.parse(text)
    except SyntaxError as e:
        report.append(f'SYNTAX {path}: {e}')
        return
    b = text.encode('utf-8')
    off = offsets(b)
    pos = lambda ln, col: off[ln - 1] + col
    stores = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            stores[n.id] = 1
        elif isinstance(n, ast.arg):
            stores[n.arg] = 1
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            stores[n.name] = 1
        elif isinstance(n, ast.ExceptHandler) and n.name:
            stores[n.name] = 1
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    edits = []          # (start, end, text)
    renames = {}        # old bound name -> new bound name

    def want(module_full, bound, asname):
        """returns (new_module_full, new_bound)"""
        if module_full in MODMAP:
            full = MODMAP[module_full]
        else:
            full = module_full
        leaf = full.split('.')[-1]
        newb = PREFERRED.get(full, leaf)
        return full, newb

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            lines = []
            for a in node.names:
                bound = a.asname or a.name.split('.')[0]
                if a.name in MODMAP or (a.asname in SHORT and a.name.startswith('pyrekordbox')):
                    full, newb = want(a.name, bound, a.asname)
                    pkg, leaf = full.rsplit('.', 1) if '.' in full else ('', full)
                    if a.name.startswith('pyrekordbox'):
                        ok = newb not in stores and (newb not in loads or newb == bound)
                        nb = newb if ok else bound
                        lines.append(f'import {full} as {nb}' if nb != full else f'import {full}')
                    else:
                        ok = (newb not in stores) and (bound not in stores)
                        if bound != newb and (newb in loads) and newb != bound:
                            ok = False
                        nb = newb if ok else bound
                        lines.append(f'from {pkg} import {leaf}' + (f' as {nb}' if nb != leaf else ''))
                    if nb != bound:
                        renames[bound] = nb
                    elif bound != newb:
                        report.append(f'KEPT alias {bound} in {path.name} (conflict)')
                else:
                    lines.append(None)
            if any(l is not None for l in lines):
                src_lines = [ast.get_source_segment(text, node)]
                keep = [f'import {a.name}' + (f' as {a.asname}' if a.asname else '') if l is None else l for a, l in zip(node.names, lines)]
                col = node.col_offset
                ind = ' ' * col if text.encode().split(b'\n')[node.lineno - 1][:col].strip() == b'' else None
                sep = '\n' + ind if ind is not None else '; '
                edits.append((pos(node.lineno, node.col_offset), pos(node.end_lineno, node.end_col_offset), sep.join(keep)))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mod = node.module
            if mod in MODMAP:        # from gm import *  /  from replay import pseudo_stored
                names = ', '.join(a.name + (f' as {a.asname}' if a.asname else '') for a in node.names)
                edits.append((pos(node.lineno, node.col_offset), pos(node.end_lineno, node.end_col_offset), f'from {MODMAP[mod]} import {names}'))
            else:
                items = []
                changed = False
                for a in node.names:
                    if a.asname in SHORT and a.name != '*':
                        full = f'{mod}.{a.name}'
                        leaf = a.name
                        newb = PREFERRED.get(full, leaf)
                        if mod in ('lib.audio_features',):
                            pass
                        ok = newb not in stores and newb not in loads or newb == a.asname
                        ok = ok and a.asname not in stores
                        if ok:
                            renames[a.asname] = newb
                            items.append(leaf + (f' as {newb}' if newb != leaf else ''))
                            changed = True
                        else:
                            items.append(f'{a.name} as {a.asname}')
                            report.append(f'KEPT alias {a.asname} in {path.name} (conflict)')
                    elif a.name in ('audio_features',) and a.asname in SHORT:
                        pass
                    else:
                        items.append(a.name + (f' as {a.asname}' if a.asname else ''))
                if changed:
                    edits.append((pos(node.lineno, node.col_offset), pos(node.end_lineno, node.end_col_offset), f'from {mod} import ' + ', '.join(items)))
    # names
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in renames and renames[n.id] != n.id:
            edits.append((pos(n.lineno, n.col_offset), pos(n.end_lineno, n.end_col_offset), renames[n.id]))
    edits.sort(key=lambda e: -e[0])
    for s_, e_, t_ in edits:
        b = b[:s_] + t_.encode('utf-8') + b[e_:]
    path.write_text(b.decode('utf-8'), encoding='utf-8')


# ---------------------------------------------------------------- 4. literal / path replacements in dev scripts
WORK_NAMES = {
    'alldata.pkl': 'alldata.pkl', 'rows.pkl': 'rows.pkl', 'db_rows.pkl': 'db_rows.pkl', 'db_rows2.pkl': 'db_rows2.pkl',
    'phase_cand2.pkl': 'phase_cand2.pkl', 'phase_cand2_info.pkl': 'phase_cand2_info.pkl', 'base2.json': 'base2.json',
    'scope.json': 'scope.json', 'foldstat.json': 'foldstat.json', 'xe.pkl': 'xe.pkl', 'ds.pkl': 'cue_dataset.pkl', 'bars.pkl': 'drop_bar_labels.pkl',
    'fine_model_new.json': 'fine_adjust_model.json', 'downbeat_model_new.json': 'downbeat_model.json',
    'cv_mlp3.npy': 'cv_mlp3.npy', 'cv_baseline_xb.npy': 'cv_baseline_xb.npy', 'cv_xb_eng_prof.npy': 'cv_xb_eng_prof.npy',
    'c6_feat.npy': 'drop_candidate_features.npy', 'c6_meta.pkl': 'drop_candidate_meta.pkl', 'c6_oe.npy': 'drop_candidate_end_oof.npy',
    'c6_os.npy': 'drop_candidate_start_oof.npy', 'c6_res.pkl': 'drop_decoder_results.pkl',
    'c6_model_start.pkl': 'drop_start_model.pkl', 'c6_model_end.pkl': 'drop_end_model.pkl',
    'fk_X.npy': 'fakeout_features.npy', 'fk_rows.pkl': 'fakeout_rows.pkl', 'fk_oof.npy': 'fakeout_oof_probabilities.npy',
    'models/fk_model.pkl': 'fakeout_end_model.pkl',
}
HERE = "os.path.dirname(os.path.abspath(__file__))"
SPECIFIC = {  # new rel path -> [(old, new)]
    'model_training/beatgrid/genre_map.py': [
        ("PD='new/pl/playlists (=genre)/'", "PD=str(paths.GENRE_PLAYLISTS)+'/'"),
        ("U='/mnt/user-data/uploads/'", "U=str(paths.EVAL_REPORTS)+'/'"),
        ("open('bundle/llm_beatgrid_bundle_v6/dev/session13/folds.json')", f"open(os.path.join({HERE},'phase_ranker_folds.json'))"),
        ("import json,re,glob,collections,sys\n", "import json,re,glob,collections,sys,os\n"),
    ],
    'model_training/beatgrid/track_metrics.py': [
        ("_p='/mnt/user-data/uploads/eval_report.json'", "_p=str(paths.EVAL_REPORTS/'eval_report.json')"),
        ("open('bundle/llm_beatgrid_bundle_v6/dev/session13/folds.json')", f"open(os.path.join({HERE},'phase_ranker_folds.json'))"),
    ],
    'model_training/beatgrid/build_fine_and_downbeat_rows.py': [
        ("CD={'old961':'cache','new698':'new/c698/cache','extra':'new/cx/cache'}",
         "CD={k:str(paths.EVENT_CACHES/k) for k in ('old961','new698','extra')}"),
    ],
    'model_training/beatgrid/fine_adjust_cross_validation.py': [("'bundle/fine_model.json'", "str(paths.MODELS_BEATGRID/'fine_adjust_model.json')")],
    'model_training/beatgrid/downbeat_cross_validation.py': [("'bundle/downbeat_model.json'", "str(paths.MODELS_BEATGRID/'downbeat_model.json')")],
    'model_training/beatgrid/build_phase_candidate_dataset.py': [
        ("CD = '/home/claude/work/cache_x/cache/'", "CD = str(paths.EVENT_CACHES / 'old961') + '/'"),
        ("REP = '/mnt/user-data/uploads/1794435802639_eval_report.json'", "REP = str(paths.EVAL_REPORTS / 'eval_report.json')"),
    ],
    'model_training/beatgrid/build_phase_scope_and_candidates.py': [
        ("'/mnt/user-data/uploads/1794435802639_eval_report.json'", "str(paths.EVAL_REPORTS / 'eval_report.json')"),
    ],
    'model_training/beatgrid/advanced_fine_adjust_cross_validation.py': [
        ("'/home/claude/exp/rows.pkl'", "str(paths.WORK / 'rows.pkl')"),
        ("f'/home/claude/exp/cv_{n.replace(\" \",\"_\").replace(\"+\",\"_\")}.npy'", "str(paths.WORK / f'cv_{n.replace(\" \",\"_\").replace(\"+\",\"_\")}.npy')"),
    ],
    'model_training/beatgrid/build_advanced_fine_adjust_rows.py': [
        ("'/mnt/user-data/uploads/eval_report_-_all_songs_wip19.json'", "str(paths.EVAL_REPORTS / 'eval_report_-_all_songs_wip19.json')"),
        ("'/home/claude/fx/**/*.npz'", "str(paths.BEAT_FEATURES) + '/**/*.npz'"),
        ("f'/home/claude/cx/allc/{i}.ff2.pkl'", "f'{paths.EVENT_CACHES}/all_songs/{i}.ff2.pkl'"),
        ("'/home/claude/exp/rows.pkl'", "str(paths.WORK / 'rows.pkl')"),
    ],
    'model_training/beatgrid/build_advanced_downbeat_rows.py': [
        ("'/mnt/user-data/uploads/eval_report_-_all_songs_wip19.json'", "str(paths.EVAL_REPORTS / 'eval_report_-_all_songs_wip19.json')"),
        ("'/home/claude/fx/**/*.npz'", "str(paths.BEAT_FEATURES) + '/**/*.npz'"),
        ("f'/home/claude/cx/allc/{i}.ff2.pkl'", "f'{paths.EVENT_CACHES}/all_songs/{i}.ff2.pkl'"),
        ("'/home/claude/exp/db_rows2.pkl'", "str(paths.WORK / 'db_rows2.pkl')"),
    ],
    'model_training/beatgrid/advanced_downbeat_cross_validation.py': [("'/home/claude/exp/db_rows.pkl'", "str(paths.WORK / 'db_rows.pkl')")],
    'model_training/beatgrid/advanced_downbeat_blend_cross_validation.py': [
        ("open('/home/claude/exp/db_cv.py')", f"open(os.path.join({HERE},'advanced_downbeat_cross_validation.py'))"),
        ("import pickle,numpy as np,warnings", "import os,pickle,numpy as np,warnings"),
    ],
    'model_training/beatgrid/train_advanced_fine_adjust_model.py': [
        ("'/home/claude/exp/rows.pkl'", "str(paths.WORK / 'rows.pkl')"),
        ("'/home/claude/b/llm_beatgrid_bundle_v6/fine_adv_model.json'", "str(paths.WORK / 'advanced_fine_adjust_model.json')"),
    ],
    'model_training/beatgrid/train_advanced_downbeat_model.py': [
        ("'/home/claude/exp/db_rows2.pkl'", "str(paths.WORK / 'db_rows2.pkl')"),
        ("'/home/claude/b/llm_beatgrid_bundle_v6/fine_adv_db_model.json'", "str(paths.WORK / 'advanced_downbeat_model.json')"),
    ],
    'model_training/cues/build_cue_dataset.py': [
        ("'/mnt/user-data/uploads/featx_slim_pkl.gz'", "str(paths.CUE_TRAINING / 'featx_slim_pkl.gz')"),
        ("'/mnt/user-data/uploads/cues.jsonl'", "str(paths.CUE_TRAINING / 'cues.jsonl')"),
    ],
    'model_training/cues/train_drop_candidate_models.py': [
        ("src = open('bars.py').read().split('X=[];Y=[]')[0]; exec(src)       # out, drop_ends, barfeat",
         "from lib.cues.drop_features import drop_ends, barfeat\nout = pickle.load(open(paths.WORK / 'cue_dataset.pkl', 'rb'))"),
    ],
    'model_training/cues/cue_rules_check.py': [("'/mnt/user-data/uploads/cues.jsonl'", "str(paths.CUE_TRAINING / 'cues.jsonl')")],
    'evaluation/compare_against_ground_truth.py': [
        ("'/home/claude/work/evcache'", "str(paths.WORK / 'event_cache')"),
        ("'/home/claude/work/compare_gt.json'", "str(paths.WORK / 'compare_against_ground_truth.json')"),
    ],
}
GLOBAL_FN = {'fk_predict': 'predict_fakeout_end', 'fk_feats': 'fakeout_candidate_features', 'bandx_track': 'compute_band_energies',
             'DbModel': 'DownbeatModel'}


def literals(path, rel):
    t = path.read_text(encoding='utf-8')
    for old, new in SPECIFIC.get(rel, []):
        if old not in t:
            report.append(f'LITERAL missing in {rel}: {old[:60]}')
        t = t.replace(old, new)
    for old, new in WORK_NAMES.items():
        t = re.sub(r'(?<![\w/.])([\'"])' + re.escape(old) + r'\1', lambda m: f"str(paths.WORK / '{new}')", t)
    path.write_text(t, encoding='utf-8')


def add_header(path, uses_paths):
    t = path.read_text(encoding='utf-8')
    lines = t.split('\n')
    i = 0
    tree = ast.parse(t)
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], 'value', None), ast.Constant) and isinstance(tree.body[0].value.value, str):
        i = tree.body[0].end_lineno
    hdr = ['import _bootstrap  # noqa: F401  (puts the project root on sys.path)']
    if uses_paths:
        hdr.append('from lib import paths')
    if 'os.path' in t and not re.search(r'^\s*import .*\bos\b', t, re.M):
        hdr.insert(0, 'import os')
    lines[i:i] = hdr
    path.write_text('\n'.join(lines), encoding='utf-8')


BOOT = (DEV / 'tools' / '_bootstrap.py').read_text(encoding='utf-8')
dev_dirs = [DEV / 'tools', DEV / 'model_training' / 'beatgrid', DEV / 'model_training' / 'cues', DEV / 'evaluation', DEV / 'experiments', DEV / 'diagnostics']
for d in dev_dirs:
    (d / '_bootstrap.py').write_text(BOOT.replace('Identical copies live in main/ and dev/tools/.', 'Identical copies live in main/ and in every dev/ topic folder.'), encoding='utf-8')

for d in dev_dirs[1:]:
    for f in sorted(d.glob('*.py')):
        if f.name == '_bootstrap.py':
            continue
        rel = f.relative_to(DEV).as_posix()
        literals(f, rel.split('dev/')[-1])
        rewrite(f, legacy=True)
        t = f.read_text(encoding='utf-8')
        add_header(f, 'paths.' in t)

# lib / main / tools: alias cleanup + function renames
for d in (PROJ / 'lib', PROJ / 'main', DEV / 'tools'):
    for f in sorted(d.rglob('*.py')):
        if f.name == '_bootstrap.py':
            continue
        rewrite(f)
for f in list(PROJ.rglob('*.py')):
    if 'archive' in f.parts:
        continue
    t = f.read_text(encoding='utf-8')
    t2 = t
    for a, b_ in GLOBAL_FN.items():
        t2 = re.sub(r'\b' + a + r'\b', b_, t2)
    if t2 != t:
        f.write_text(t2, encoding='utf-8')

# whole-word renames where the old short name was a function parameter / conflicting local
def word_rename(rel, pairs):
    f = PROJ / rel
    t = f.read_text(encoding='utf-8')
    for a, b_ in pairs:
        n = len(re.findall(r'\b' + a + r'\b', t))
        t = re.sub(r'\b' + a + r'\b', b_, t)
        report.append(f'renamed {a}->{b_} in {rel}: {n} places')
    f.write_text(t, encoding='utf-8')
word_rename('main/predict_beatgrids.py', [('rb', 'rekordbox_database')])
word_rename('main/predict_cues.py', [('rb', 'rekordbox_database'), ('M', 'masterdb_models')])
word_rename('dev/tools/evaluate_beatgrid_on_library.py', [('fe', 'ground_truth')])
for rel in ('lib/audio_features.py', 'lib/beatgrid/advanced_fine_adjust.py'):
    f = PROJ / rel
    t = f.read_text(encoding='utf-8')
    t = t.replace('from lib.beatgrid import grid_pipeline as P', 'from lib.beatgrid import grid_pipeline')
    t = re.sub(r'\bP\.(?=[A-Za-z_])', 'grid_pipeline.', t)
    f.write_text(t, encoding='utf-8')

# archive README
rd = ['# dev/archive', '', 'Files that are not part of a current workflow (superseded versions, one-off checks, research code). They keep their OLD flat imports and',
      'hardcoded paths and are NOT expected to run. Decide per file whether to keep or delete; nothing here is used by main/, lib/ or the other dev folders.', '',
      '| file | what it is |', '|---|---|']
for k in sorted(archived):
    rd.append(f'| `{k}` | {archived[k]} |')
(DEV / 'archive' / 'README.md').write_text('\n'.join(rd) + '\n', encoding='utf-8')
print('\n'.join(report))
print('archived', len(archived), 'moved', len(MOVES))
