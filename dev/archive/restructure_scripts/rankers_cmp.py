"""usage: python rankers_cmp.py ROOT out.json  - lib.beatgrid.rankers on random events/sections + shipped GB/LR models; compare ref vs new with cmp."""
import sys,json
root,outp=sys.argv[1:3]; sys.path.insert(0,root)
import numpy as np
from lib.beatgrid import rankers as R
rng=np.random.default_rng(5); out=[]
def events(period=0.4286):
    n=600; t=np.sort(rng.random(n)*120); c=rng.integers(0,2,n); w=rng.random(n)
    dt=0.001; L=int(125/dt)
    d=dict(t=t,w=w,c=c,tl=t+rng.random(n)*0.002,nk=int((c==0).sum()),ns=int((c==1).sum()),nov_dt=dt,nov_low=rng.random(L).astype(np.float32),nov_mid=rng.random(L).astype(np.float32),bass=rng.random(2000).astype(np.float32)*3,bass_rate=16.0)
    return d
for trial in range(6):
    ev=events(); period=0.4+0.05*trial
    sec=dict(period_s=period,anchor_s=0.1+0.01*trial,start_s=2.0,end_s=100.0,rms_ms=2.5,fit_rms_ms=3.0,refine=dict(shift_ms=1.0,rejected_shift_ms=0.5))
    p,x=R.phase_candidates(ev,sec); out.append([None if p is None else p.tolist(), None if x is None else x.tolist()])
    out.append(R.downbeat_candidates(ev,sec,0.1).tolist())
    out.append(R.fine_features(ev,sec).tolist())
    sg=R._beat_signals(ev,sec,0.1); out.append({k:np.asarray(v).tolist() for k,v in sg.items()})
    out.append(float(R.wrap(0.3+trial,0.4)))
gb=R.GB.load(f'{root}/data/models/beatgrid/fine_adjust_model.json')
lr_d=json.load(open(f'{root}/data/models/beatgrid/downbeat_model.json'))
out.append(gb.proba(rng.random((7,len(R.PHASE_FEATS)))).tolist() if False else None)
nfeat=int(max(int(max(t['feat'])) for t in gb.trees))+1
out.append(gb.raw(rng.random((9,nfeat))).tolist())
lr=R.LRModel(lr_d['lr'] if 'lr' in lr_d else lr_d)
out.append(lr.proba(rng.random((5,len(lr.mu)))).tolist())
json.dump(out,open(outp,'w'),sort_keys=True)
