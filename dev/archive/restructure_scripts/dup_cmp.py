import sys,ast,numpy as np,types
sys.path.insert(0,'out/dj_library_analysis')
from lib.cues import drop_features as lib
def funcs(path,names,extra=''):
    src=open(path,encoding='utf-8').read(); tree=ast.parse(src)
    keep=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names or isinstance(n,ast.Assign) and any(getattr(t,'id',None) in('GEN','OFF','COLS') for t in n.targets)]
    m=types.ModuleType('x'); m.np=np; exec(compile(ast.Module(body=keep,type_ignores=[]),path,'exec'),m.__dict__); return m
a=funcs('out/dj_library_analysis/dev/model_training/cues/extract_drop_bar_labels.py',['drop_ends','barfeat'])
b=funcs('out/dj_library_analysis/dev/model_training/cues/train_drop_candidate_models.py',['norm_feats','phase_feats'])
rng=np.random.default_rng(5); ok=True
for _ in range(4):
    nb=int(rng.integers(40,90))*4
    t=dict(BE=rng.random((nb,12)).astype(np.float32)*5,BX=rng.standard_normal((nb,2,22)).astype(np.float32)*20,pl=['Riddim'],bpm=140.0,phase=int(rng.integers(0,4)),
           hot={5:float(rng.integers(8,16)*2),9:float(rng.integers(60,80))},mem=[float(x) for x in sorted(rng.integers(0,90,12))])
    for mod,name in ((a,'drop_ends'),(a,'barfeat'),(b,'norm_feats'),(b,'phase_feats')):
        x=getattr(mod,name)(t); y=getattr(lib,name)(t)
        fx=x if isinstance(x,tuple) else (x,); fy=y if isinstance(y,tuple) else (y,)
        if not all((np.array_equal(p,q) if isinstance(p,np.ndarray) else p==q) for p,q in zip(fx,fy)): print('DIFF',name); ok=False
print('DUPLICATES IDENTICAL' if ok else 'DUPLICATES DIFFER')
