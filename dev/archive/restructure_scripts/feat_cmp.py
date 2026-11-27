"""usage: python3 feat_cmp.py REF_ROOT NEW_ROOT  (absolute or relative project roots; ref may have the old OR the new function names).
Compares drop_features (7 functions, 8 random tracks, barfeat with phase 1..3) and fakeout_candidate_features (6 tracks x 3 drop bars) bit by bit. Prints FEATURES IDENTICAL.
(wip30 rewrite: the old version had hardcoded sandbox paths and old function names)"""
import sys,importlib.util,numpy as np
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
R,N=sys.argv[1],sys.argv[2]
ref=load(f'{R}/lib/cues/drop_features.py','ref_df'); new=load(f'{N}/lib/cues/drop_features.py','new_df')
names={'track_features':'track_features','barfeat':'bar_level_features','beat_feats':'beat_resolved_features','band_feats':'eighth_note_band_features','norm_feats':'normalized_bar_features','phase_feats':'phase_alignment_features','drop_ends':'drop_ends'}
rng=np.random.default_rng(3); ok=True; checks=0
for trial in range(8):
    nb=int(rng.integers(40,90))*4
    t=dict(BE=rng.random((nb,12)).astype(np.float32)*5,BX=rng.standard_normal((nb,2,22)).astype(np.float32)*20,pl=['Riddim','140'],bpm=140.0,phase=0,
           hot={5:float(rng.integers(8,16)*2),9:float(rng.integers(60,80))},mem=[float(x) for x in sorted(rng.integers(0,90,12))])
    for o,n in names.items():
        a=(getattr(ref,o,None) or getattr(ref,n))(t); b=getattr(new,n)(t); checks+=1
        fa=a if isinstance(a,tuple) else (a,); fb=b if isinstance(b,tuple) else (b,)
        same=len(fa)==len(fb) and all((np.array_equal(x,y) if isinstance(x,np.ndarray) else x==y) for x,y in zip(fa,fb))
        if not same: print('DIFF',o,trial); ok=False
    for ph in (1,2,3):
        t2=dict(t,phase=ph); a=(getattr(ref,'barfeat',None) or ref.bar_level_features)(t2); b=new.bar_level_features(t2); checks+=1
        if not (np.array_equal(a[0],b[0]) and a[1]==b[1]): print('DIFF barfeat phase',ph); ok=False
for o,n in (('GEN','GENRE_PLAYLIST_NAMES'),('OFF','CANDIDATE_BAR_OFFSETS'),('COLS','BAR_FEATURE_COLUMNS')):
    if (getattr(ref,o,None) or getattr(ref,n))!=getattr(new,n): print('DIFF const',o); ok=False
import os
def loadfk(root,name):
    for k in [k for k in sys.modules if k=='lib' or k.startswith('lib.')]: del sys.modules[k]
    sys.path.insert(0,os.path.abspath(root)); m=load(f'{root}/lib/cues/fakeout_predictor.py',name); sys.path.pop(0); return m
rf=loadfk(R,'ref_fk'); nf=loadfk(N,'new_fk')
if (getattr(rf,'GEN',None) or rf.GENRE_PLAYLIST_NAMES)!=nf.GENRE_PLAYLIST_NAMES: print('DIFF fk GEN'); ok=False
for trial in range(6):
    nb=int(rng.integers(150,260))
    t=dict(BE=rng.random((nb,12)).astype(np.float32)*5,BX=rng.standard_normal((nb,2,22)).astype(np.float32)*20,pl=['Riddim'],bpm=140.0)
    for S in (3.0,8.0,12.5):
        a=rf.fakeout_candidate_features(t,S); b=nf.fakeout_candidate_features(t,S); checks+=1
        if not (np.array_equal(a[0],b[0]) and np.array_equal(a[1],b[1])): print('DIFF fakeout',trial,S); ok=False
print('FEATURES IDENTICAL' if ok else 'FEATURES DIFFER','checks',checks)
