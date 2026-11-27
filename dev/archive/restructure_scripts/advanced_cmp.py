"""usage: python advanced_cmp.py ROOT out.json (run from the work folder that has syn/*.wav; see handoff) - advanced_fine_adjust old vs new."""
import sys,json,tempfile,copy
root,outp=sys.argv[1:3]; sys.path.insert(0,root)
import numpy as np
from lib.beatgrid import advanced_fine_adjust as A, track_job
rng=np.random.default_rng(3); out=[]
sec_fake=[dict(start_s=0,end_s=100,rms_ms=4.0,fit_rms_ms=4.0,fine_raw_ms=0.1,downbeat=dict(scores=[0.5,0.2,0.2,0.1],q=0))]
out+= [A.needs(sec_fake),A.needs([dict(start_s=0,end_s=10)]),A.mode(),A.wants_downbeat(sec_fake)]
for t in range(5):
    n=60; W=rng.random((n,4,61)).astype(np.float32); Wk=np.arange(n)*2; Wpar=np.zeros(n,int); Wraw=rng.random((n,4,244)).astype(np.float32)
    r=A.window_features(W,Wk,Wpar,Wraw); out.append([r[0].tolist(),r[1].tolist()])
    BE=rng.random((100,4,3)); out.append(A.downbeat_new_features(BE,0.1,0.43,0.1,1.0,40.0).tolist())
m=A.load_model(); out.append(m.predict(rng.random((3,200+0))[:, :1].repeat(1,1)).tolist() if False else None)
# model predictions need the right feature count
nf=max(int(max(tr['feat'])) for tr in m.hgb.trees)+1
mm=m.mlps[0]['mean'].shape[0]
out.append(m.predict(rng.random((4,mm))).tolist())
dm=getattr(A,'load_downbeat_model',getattr(A,'load_db_model',None))()
nf2=dm.lr.mu.shape[0]; out.append(dm.proba(rng.random((4,nf2))).tolist())
import tempfile
d=tempfile.mkdtemp()
for name,bpm in (('a140',140.0),('c150',150.0)):
    wav=f'syn/{name}.wav'
    ev,secs=track_job.detect(d,wav,name,bpm)
    secs2=copy.deepcopy(secs); ok=A.attach_be(events=ev,sections=secs2,audio=wav) if False else None
    try: ok=getattr(A,'attach_band_energies',getattr(A,'attach_be',None))(ev,secs2,wav)
    except Exception as e: ok=repr(e)
    out.append(ok)
    if ok is True: out.append(json.loads(json.dumps(ev['adv_be']['BE'].tolist())))
    s3=A.apply(ev,copy.deepcopy(secs),wav); out.append(json.loads(json.dumps([{k:v for k,v in s.items() if isinstance(v,(int,float,str,bool,type(None)))} for s in s3 if s],default=str)))
json.dump(out,open(outp,'w'),sort_keys=True,default=str)
