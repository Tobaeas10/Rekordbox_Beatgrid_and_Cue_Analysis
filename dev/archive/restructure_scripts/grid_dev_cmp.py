"""usage: python grid_dev_cmp.py ROOT OUT.json -- ROOT must be a THROWAWAY copy (writes/overwrites ROOT/debug/work). Synthetic rows -> beatgrid training / CV dev scripts; dumps stdout + hashes of written files."""
import sys,os,pickle,json,subprocess,hashlib,glob,numpy as np
root=os.path.abspath(sys.argv[1]); out=sys.argv[2]; wd=os.path.join(root,'debug','work'); os.makedirs(wd,exist_ok=True)
rng=np.random.default_rng(7); n=60
rows=[dict(id=f'a{i}',y=float(rng.normal(0,6)),xb=rng.random(8),eng=rng.random(14),prof=rng.random(20),name='x') for i in range(n)]
pickle.dump(rows,open(wd+'/rows.pkl','wb'))
db=[dict(id=f'b{i}',g=None,X=rng.random((4,10)),Xn=rng.random((4,6)),qs=int(rng.integers(0,4))) for i in range(n)]
pickle.dump(db,open(wd+'/db_rows2.pkl','wb'))
FD=[dict(x=rng.random(80),y=float(rng.normal(0,6)),g=['dubstep','dnb','140','jungle'][i%4]) for i in range(n)]
DD=[dict(X=rng.random((4,7)),qs=int(rng.integers(0,4)),g='dnb') for i in range(n)]
pickle.dump((FD,DD),open(wd+'/alldata.pkl','wb'))
res={}
for s in ['train_advanced_downbeat_model','train_advanced_fine_adjust_model','train_fine_adjust_and_downbeat_models','advanced_fine_adjust_cross_validation','advanced_fine_adjust_mlp_cross_validation','fine_adjust_cross_validation']:
    r=subprocess.run([sys.executable,f'dev/model_training/beatgrid/{s}.py'],cwd=root,capture_output=True,text=True)
    res[s]=[r.returncode,r.stdout[-1500:],r.stderr[-60:]]
for f in sorted(glob.glob(wd+'/*.json')+glob.glob(wd+'/cv_*.npy')):
    res[os.path.basename(f)]=hashlib.md5(open(f,'rb').read()).hexdigest()
json.dump(res,open(out,'w'),indent=1,sort_keys=True)
