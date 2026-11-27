"""usage: python diag_dev_cmp.py ROOT OUT.json -- runs the numeric dev/diagnostics parts on synthetic audio/events (needs scipy). Plot scripts and ffmpeg-based mains are not run."""
import sys,os,json,pickle,subprocess,tempfile,numpy as np
root=os.path.abspath(sys.argv[1]); out=sys.argv[2]; rng=np.random.default_rng(5); res={}
sys.path.insert(0,root); sys.path.insert(0,root+'/dev/diagnostics'); os.chdir(root)
sr=44100; y=(rng.normal(0,.05,sr*12)).astype(np.float32)
for k in range(0,24): y[int(k*.4*sr):int(k*.4*sr)+300]+=np.hanning(300).astype(np.float32)
import band_novelty_probe as b, check_phase_by_band as c
nv,dt=b.novelty(y,sr); res['novelty']={k:[float(v.sum()),len(v)] for k,v in nv.items()}; res['dt']=dt
res['fold_phase']=c.fold_phase(y,sr,0.0,0.4,0.0,11.0)
td=tempfile.mkdtemp(); p=td+'/x.wav'
pickle.dump((nv,dt,12.0),open(p+'.nov','wb'))
r=subprocess.run([sys.executable,root+'/dev/diagnostics/fold_novelty_test.py',p,'150'],cwd=root,capture_output=True,text=True); res['fold_test']=[r.returncode,r.stdout,r.stderr[-200:] if r.returncode else '']
t=np.sort(rng.random(300)*30); ev=dict(t=t,c=rng.integers(0,2,300),w=rng.random(300),dur=30.0,nk=100,ns=100)
pickle.dump(ev,open(td+'/e.pkl','wb'))
r=subprocess.run([sys.executable,root+'/dev/diagnostics/print_event_residuals.py',td+'/e.pkl','0.2','0.4'],cwd=root,capture_output=True,text=True); res['residuals']=[r.returncode,r.stdout,r.stderr[-200:] if r.returncode else '']
json.dump(res,open(out,'w'),indent=1,sort_keys=True,default=str)
