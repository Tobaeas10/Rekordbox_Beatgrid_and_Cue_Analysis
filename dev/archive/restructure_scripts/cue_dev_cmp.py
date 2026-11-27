"""usage: python cue_dev_cmp.py ROOT OUT.json  -- runs the cue dev scripts on synthetic data in ROOT/debug and dumps results"""
import sys,os,gzip,pickle,json,subprocess,shutil,numpy as np,hashlib
root=os.path.abspath(sys.argv[1]); out=sys.argv[2]
cd=os.path.join(root,'debug','cue_training'); wd=os.path.join(root,'debug','work')
shutil.rmtree(os.path.join(root,'debug'),ignore_errors=True); os.makedirs(cd); os.makedirs(wd)
rng=np.random.default_rng(5); T=60/140; t0=0.1
fx={};bx={};lines=[]
for i in range(14):
    tid=f't{i}'; D=int(rng.integers(8,16))*2; H=D+64; nbars=H+48; nb=nbars*4
    fx[tid]=dict(info_n_sections=1,info_period_s=T,info_lattice_t0_s=t0,BE=(rng.random((nb,12))*5).astype(np.float32))
    bx[tid]=(rng.standard_normal((nb,2,22))*20).astype(np.float32)
    ms=lambda b:(t0+4*b*T)*1000
    cues=[dict(kind=5,bar=D,in_ms=ms(D)),dict(kind=6,bar=H,in_ms=ms(H)),dict(kind=0,bar=D+32,in_ms=ms(D+32)),dict(kind=0,bar=H+32,in_ms=ms(H+32)),dict(kind=0,bar=D+4,in_ms=ms(D+4))]
    lines.append(dict(id=tid,name=f'Song {i} (4B) (2D 4B)',grid=dict(multi_tempo=False,first_ms=100.0,first_bar_beat_idx=0),cues=cues,playlists=['Riddim','140'],length_s=200.0))
with gzip.open(os.path.join(cd,'beat_features_slim.pkl.gz'),'wb') as h: pickle.dump(fx,h)
with gzip.open(os.path.join(cd,'band_features_slim.pkl.gz'),'wb') as h: pickle.dump(bx,h)
with open(os.path.join(cd,'cues.jsonl'),'w') as h: h.write('\n'.join(json.dumps(l) for l in lines))
def run(args):
    r=subprocess.run([sys.executable]+args,cwd=root,capture_output=True,text=True); return (r.returncode,r.stdout[-600:],r.stderr[-400:])
res={}
res['build']=run(['dev/model_training/cues/build_cue_dataset.py',os.path.join(cd,'beat_features_slim.pkl.gz'),os.path.join(cd,'cues.jsonl'),os.path.join(cd,'band_features_slim.pkl.gz')])
ds=pickle.load(open(os.path.join(wd,'cue_dataset.pkl'),'rb')); res['dataset']=[(d['id'],d['name'],d['T'],d['hot'],d['mem'],float(d['BE'].sum()),float(d['BX'].sum()) if d['BX'] is not None else None) for d in ds]
res['train']=run(['dev/model_training/cues/train_drop_candidate_models.py','--fold-count','2','--maximum-iterations','3','--fit-final-models'])
res['labels']=run(['dev/model_training/cues/cue_labels.py'])
for f in ('drop_candidate_start_oof.npy','drop_candidate_end_oof.npy'):
    p=os.path.join(wd,f); res[f]=hashlib.md5(np.load(p).tobytes()).hexdigest() if os.path.exists(p) else None
for f in ('drop_start_model.pkl','drop_end_model.pkl'):
    p=os.path.join(wd,f)
    if os.path.exists(p):
        m=pickle.load(open(p,'rb')); res[f]=hashlib.md5(m.predict_proba(np.random.default_rng(0).random((50,m.n_features_in_))).tobytes()).hexdigest()
# fakeout files
n=40; Gp=np.repeat(np.arange(10),4); Y=(rng.random(n)<.2).astype(int); Y[::4]=1
rows=[(f't{g}',int(g%2)) for g in range(10)]; X=rng.random((n,6)).astype(np.float32)
pickle.dump((rows,Y,Gp),open(os.path.join(wd,'fakeout_rows.pkl'),'wb')); np.save(os.path.join(wd,'fakeout_features.npy'),X); np.save(os.path.join(wd,'fakeout_oof_probabilities.npy'),rng.random(n))
res['fk_eval']=run(['dev/model_training/cues/fakeout_evaluation.py'])
res['fk_train']=run(['dev/model_training/cues/train_fakeout_model.py'])
p=os.path.join(wd,'fakeout_end_model.pkl')
if os.path.exists(p): m=pickle.load(open(p,'rb')); res['fk_model']=hashlib.md5(m.predict_proba(X).tobytes()).hexdigest()
json.dump(res,open(out,'w'),indent=1,sort_keys=True,default=str)
