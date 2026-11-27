"""usage: python tools_cmp.py ROOT out.json  - dev/tools helpers + main/combined split_args + populate_env text helpers, old vs new."""
import sys,json,random,importlib.util,os
root,outp=sys.argv[1:3]; root=os.path.abspath(root); sys.path.insert(0,root)
from unittest.mock import MagicMock
for m in ['pyrekordbox','pyrekordbox.masterdb','pyrekordbox.db6','pyrekordbox.anlz','pyrekordbox.utils','sqlalchemy','sqlalchemy.orm']: sys.modules.setdefault(m,MagicMock())
from types import SimpleNamespace as NS
def load(rel):
    sys.path.insert(0,os.path.dirname(os.path.join(root,rel)))
    spec=importlib.util.spec_from_file_location(os.path.basename(rel)[:-3],os.path.join(root,rel)); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
out=[]
ev=load('dev/tools/evaluate_beatgrid_on_library.py'); ex=load('dev/tools/extract_band_features.py'); both=load('main/predict_beatgrids_and_cues.py'); po=load('main/populate_env.py'); pb=load('main/predict_beatgrids.py')
from lib.rekordbox import ground_truth as gt
f1=getattr(gt,'format_one_decimal',None) or gt.f1
rnd=random.Random(3)
sec=dict(start_s=0.0,end_s=100.5,bpm=140.0,offset_mod_beat_ms=1.5,offset_mod_half_beat_ms=-0.5,err_vs_model_ms=0.3,spread_p05=-1.0,spread_p95=2.0,spread_worst=3.0,spread_rms=1.1,parity=dict(on_kick=5,on_snare=6,off_kick=1,off_snare=0,flipped=True,method='x'),refine=dict(shift_ms=0.4),phase_shift_ms=2)
for case in range(6):
    d=dict(sample_rate=44100,rekordbox_bpm=140.0,header=dict(start_time='0.05',itunsmpb=' 0000 abc',encoder='lame'),ground_truth=dict(bpm=140.0) if case%2 else None,rb_vs_ground_truth=dict(median=0.1,worst=-2.2) if case%2 else None,
      sections=[sec, dict(start_s=1.0,end_s=2.0,bpm=150.0,n_rb_beats=3,parity=None)],offset_model=dict(ms=1.0,status='ok'),
      dry_run=rnd.choice([None,dict(ok=True,n_built=10,n_stored=11,diff_median_ms=0.1,diff_p95_abs_ms=1.2,diff_max_abs_ms=2.3,numbering_shift=case%2,numbering_match_frac=0.9,first_built_ms=10,first_stored_ms=11),dict(ok=False,reason='r')]),
      assess=rnd.choice([None,dict(level='wrong',reasons=['a','b'])]),error=rnd.choice([None,'boom']))
    try: out.append(ev.report_lines('Name %d'%case,'.wav',d,f1))
    except Exception as e: out.append(repr(e))
# pick_rows
class R:
    def __init__(s,i): s.ID=i; s.rb_local_deleted=False
rows=[R(i) for i in range(40)]
class Q:
    def __init__(s,r): s.r=r
    def all(s): return s.r
class DB:
    def query(s,m): return Q(rows)
fake=NS(playlist_rows=lambda db,name:(list(rows[:12]),[]))
for a in [NS(ids='1,5,7',track_ids='1,5,7',all=False,all_tracks=False,playlist=None,seed=1,limit=0,track_limit=0,offset=0,batch_offset=0,per_playlist=3),NS(ids='',track_ids='',all=True,all_tracks=True,playlist=None,seed=2,limit=7,track_limit=7,offset=1,batch_offset=1,per_playlist=3),NS(ids='',track_ids='',all=False,all_tracks=False,playlist=['x','y'],seed=1,limit=0,track_limit=0,offset=1,batch_offset=1,per_playlist=4)]:
    out.append([r.ID for r in ev.pick_rows(DB(),a,fake,None)])
# split_args
for argv in (['--since-hours','4','--force','--playlist','x','--minimum-confidence=0.3','--parallel-workers','2','--dry-run'],['--names','abc','--skip-likely-wrong','--plain']): out.append(both.split_args(argv))
# populate_env text helpers
txt='A=1\n# c\nRB_KEY = "x y"\nRB_DB=/p\n'
out.append(po.parse_env(txt)); out.append(po.set_value(txt.split('\n'),'RB_DB','/new')); out.append(po.set_value(txt.split('\n'),'NEWK','v'))
# beatgrid main helpers
import tempfile
from pathlib import Path
d=Path(tempfile.mkdtemp()); (d/'DAT.x').write_bytes(b'12'); (d/'EXT.x').write_bytes(b'abc')
out.append(pb.stable({'DAT':d/'DAT.x','EXT':d/'EXT.x','2EX':d/'DAT.x'})is not None); out.append(pb.stable({'DAT':d/'DAT.x'}))
out.append(pb._merge_review({'a':'uncertain','b':'wrong'},['a','c'],{'b':'uncertain','d':'wrong'}))
# extract_band_features.job on a synthetic wav
r=ex.job(dict(id='t1',src=os.path.join('/home/claude/work/syn','a140.wav'),t0=0.2,T=0.4286,nb=60))
import numpy as np
out.append([r[0],None if r[1] is None else [list(map(float,np.asarray(r[1]).ravel()[:50])),list(np.asarray(r[1]).shape)],r[2]])
Path(outp).write_text(json.dumps(out,default=str,indent=0)); print('ok',len(out))
