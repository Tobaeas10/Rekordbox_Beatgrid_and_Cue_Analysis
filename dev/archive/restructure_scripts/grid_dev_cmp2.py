"""usage: python grid_dev_cmp2.py ROOT OUT.json -- ROOT must be a THROWAWAY copy (overwrites ROOT/debug/work, eval_reports, event_caches).
Synthetic data -> remaining dev/model_training/beatgrid scripts (downbeat CV x3, phase ranker CV, phase scope/candidate builders,
fine+downbeat row builder, track_metrics); dumps stdout and md5 of written files. genre_map/replay_before_refinement are not run."""
import sys,os,pickle,json,subprocess,hashlib,glob,shutil,numpy as np
root=os.path.abspath(sys.argv[1]); out=sys.argv[2]; dbg=os.path.join(root,'debug')
for d in ('work','eval_reports','event_caches/old961'): shutil.rmtree(os.path.join(dbg,d),ignore_errors=True); os.makedirs(os.path.join(dbg,d))
wd=os.path.join(dbg,'work'); rng=np.random.default_rng(11); n=60
pickle.dump([dict(id=f'b{i}',X=rng.random((4,10)),Xn=rng.random((4,6)),qs=int(rng.integers(0,4))) for i in range(n)],open(wd+'/db_rows.pkl','wb'))
FD=[dict(x=rng.random(80),y=float(rng.normal(0,6)),g='dnb') for i in range(n)]
DD=[dict(X=rng.random((4,34)),qs=int(rng.integers(0,4)),g=['dnb','140','jungle'][i%3]) for i in range(n)]
pickle.dump((FD,DD),open(wd+'/alldata.pkl','wb'))
sys.path.insert(0,root); from lib.beatgrid import rankers
F=rankers.PHASE_FEATS; ids=[f't{i}' for i in range(40)]; recs=[]
for i in ids:
    for k in range(4):
        d=dict(zip(F,rng.random(len(F)))); d['is_ours']=float(k==0); d.update(id=i,label=int(rng.random()<(0.6 if k==0 else 0.2))); recs.append(d)
import pandas as pd
pd.DataFrame(recs).to_pickle(wd+'/phase_cand2.pkl'); pd.DataFrame([dict(id=i,ours_ok=int(rng.random()<0.6)) for i in ids]).to_pickle(wd+'/phase_cand2_info.pkl')
# events + reports for the builders
def events():
    m=6000; dt=0.01; t=np.sort(rng.random(400)*55); return dict(t=t,c=rng.integers(0,3,400),w=rng.random(400)+.1,nov_mid=rng.random(m),nov_low=rng.random(m),nov_dt=dt,nk=50,ns=40,tl=t)
rep=[]; scope=[]
for i in ids:
    bpm=float(rng.choice([140,174,150])); pickle.dump(events(),open(f'{dbg}/event_caches/old961/{i}.ff2.pkl','wb'))
    sec=dict(bpm=bpm,start_s=2.0,end_s=50.0,anchor_ms=float(rng.random()*300),err_vs_model_ms=float(rng.normal(0,6)),offset_mod_beat_ms=1.0,fit_rms_ms=3.0,fine_shift_ms=None,refine=None)
    rep.append(dict(id=i,artist='A',title=f'T{i}',sections=[sec],n_kicks=20,n_snares=10,offset_model=dict(ms=100.0),downbeat=dict(q=1),rekordbox_bpm=bpm,
        dry_run=dict(ok=True,diff_median_ms=float(rng.normal(0,4)),diff_p95_abs_ms=float(rng.random()*14),numbering_shift=int(rng.integers(0,2)),n_built=100,n_stored=100,numbering_match_frac=1.0)))
    scope.append(dict(id=i))
json.dump(rep,open(dbg+'/eval_reports/eval_report.json','w')); json.dump(scope,open(wd+'/scope.json','w'))
# base2.json for build_phase_candidate_dataset
base={r['id']:dict(secs=[dict(start_s=2.0,end_s=50.0,bpm=r['sections'][0]['bpm'],period_s=60/r['sections'][0]['bpm'],anchor_s=r['sections'][0]['anchor_ms']/1000,rms_ms=3.0,anchor_ref_s=r['sections'][0]['anchor_ms']/1000+.002)]) for r in rep}
json.dump(base,open(wd+'/base2.json','w'))
res={}
for s in ['advanced_downbeat_cross_validation','advanced_downbeat_blend_cross_validation','downbeat_cross_validation','phase_ranker_cross_validation','build_phase_scope_and_candidates','build_phase_candidate_dataset','build_fine_and_downbeat_rows','track_metrics']:
    r=subprocess.run([sys.executable,f'dev/model_training/beatgrid/{s}.py'],cwd=root,capture_output=True,text=True)
    res[s]=[r.returncode,r.stdout[-2500:],r.stderr[-300:]]
for f in sorted(glob.glob(wd+'/phase_cand*.pkl')+glob.glob(wd+'/alldata.pkl')+glob.glob(root+'/phase_cand.pkl')):
    res[os.path.basename(f)]=hashlib.md5(open(f,'rb').read()).hexdigest() if 'alldata' not in f else hashlib.md5(open(f,'rb').read()).hexdigest()
json.dump(res,open(out,'w'),indent=1,sort_keys=True)
