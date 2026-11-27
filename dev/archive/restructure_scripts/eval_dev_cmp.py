"""usage: python eval_dev_cmp.py ROOT OUT.json -- THROWAWAY copy. Runs dev/evaluation/gross_failure_flag_study.py on a synthetic report and compare_against_ground_truth.compare() with a stubbed grid_pipeline."""
import sys,os,json,subprocess,tempfile,importlib,numpy as np
root=os.path.abspath(sys.argv[1]); out=sys.argv[2]; rng=np.random.default_rng(3)
rd=root+'/debug/eval_reports'; os.makedirs(rd,exist_ok=True)
rep=[dict(id=f'i{i}',artist='A',title=f'T{i}',assess=dict(level=['ok','check'][i%2],why=[]),sections=[dict(fit_rms_ms=float(rng.random()*8))]*(1+i%2),
  dry_run=dict(ok=i%7!=0,diff_median_ms=float(rng.normal(0,12)),diff_p95_abs_ms=float(rng.random()*14),numbering_shift=i%3==0 and 1 or 0,n_built=100,n_stored=100+i%5)) for i in range(50)]
json.dump(rep,open(rd+'/eval_report.json','w'))
res={}
os.makedirs(root+'/debug/genre_playlists',exist_ok=True)
for fn in ['Dubstep','Riddim','Tearout','140','DnB','Liquid Dnb&Jungle','Jungle','2-Step','UKG (4x4 only)']:
    open(f'{root}/debug/genre_playlists/{fn}.txt','wb').write('hdr\tartist\ttitle\n'.encode('utf-16'))
r=subprocess.run([sys.executable,'dev/evaluation/gross_failure_flag_study.py'],cwd=root,capture_output=True,text=True); res['gross']=[r.returncode,r.stdout,r.stderr[-60:] if r.returncode else '']
sys.path.insert(0,root); sys.path.insert(0,root+'/dev/evaluation'); os.chdir(root)
from lib.beatgrid import grid_pipeline as gp
ev=dict(dur=100.0)
gp.get_events=lambda a: ev; gp.block_scans=lambda e: 1; gp.find_sections=lambda b:[dict(k=1),dict(k=2)]
gp.fit_section=lambda e,s: dict(period_s=0.4,anchor_s=0.1*s['k'],start_s=0,end_s=40,bpm=150.0)
import dev.evaluation.compare_against_ground_truth as c
fd=tempfile.mkdtemp(); open(fd+'/a.wav','w').write('x')
beats=[[i,1,400.0*i+3.7+rng.normal(0,1)] for i in range(100)]
json.dump(dict(rb_grid=dict(beats=beats),ground_truth=dict(bpm=150.0,fit_rms_ms=2.0),rekordbox_bpm=150.0,sample_rate=44100),open(fd+'/ground_truth.json','w'))
res['compare']=c.compare(fd)
res['compare']['folder']='x'
# review_queue_measurement + replay_cached_events pieces
import pickle
os.makedirs(root+'/debug/work',exist_ok=True)
FD=[dict(id=f'i{i}',x=rng.random(30),y=float(rng.normal(0,6))) for i in range(60)]
DD=[dict(id=f'i{i}',X=rng.random((4,9)),qs=int(rng.integers(0,4))) for i in range(60)]
pickle.dump((FD,DD),open(root+'/debug/work/alldata.pkl','wb'))
r=subprocess.run([sys.executable,'dev/evaluation/review_queue_measurement.py'],cwd=root,capture_output=True,text=True); res['review']=[r.returncode,r.stdout,r.stderr[-200:] if r.returncode else '']
import dev.evaluation.replay_cached_events as rc
rg=dict(tempos_bpm=[140.0],n_beats=12,first_downbeat_ms=1000.0,first_beat_ms=400.0)
res['pseudo']=rc.pseudo_stored(dict(rb_grid=rg)); res['pseudo_none']=rc.pseudo_stored(dict(rb_grid=dict(rg,tempos_bpm=[1,2])))
class M:
    block_scans=staticmethod(lambda e:'b'); find_sections=staticmethod(lambda b:[1,2]); fit_section=staticmethod(lambda e,x:dict(x=x))
    clean_sections=staticmethod(lambda e,raw,fits:fits); fix_rekordbox_ratio=staticmethod(lambda e,raw,fits,bpm:fits)
    refine_anchor=staticmethod(lambda e,s:dict(s,refined=1)); fix_parity=staticmethod(lambda e,s,first:dict(s,first=first))
    snare_override=staticmethod(lambda e,s:s); phase_fix=staticmethod(lambda e,s:s)
res['offline']=rc.detect_offline({},140.0,M)
json.dump(res,open(out,'w'),indent=1,sort_keys=True,default=str)
