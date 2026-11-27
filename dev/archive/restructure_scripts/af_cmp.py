"""usage: python3 af_cmp.py REF_ROOT NEW_ROOT (absolute paths; both trees must have the NEW function names band_envelopes_1ms/band_envelope_array, i.e. wip22 or later). Prints 'audio_features identical True'. (wip30: paths are arguments now)"""
import sys,importlib,numpy as np,pickle
def run(root,new):
    for m in [k for k in sys.modules if k=='lib' or k.startswith('lib.')]: del sys.modules[m]
    sys.path.insert(0,root); from lib import audio_features as af
    rng=np.random.RandomState(0); sr=44100; y=(rng.randn(sr*8)*.1).astype(np.float32)
    env_fn=af.band_envelopes_1ms if new else af._env1k
    band_fn=af.band_envelope_array if new else af.band_env
    E,dt=env_fn(y,sr)
    section=dict(period_s=0.4286,start_s=0.5,end_s=11,anchor_s=0.3)
    w,E2,dt2,n,c=af.windows(dict(dur=12.0),section,0.3,y,sr)
    be,t0=af.beat_energies(E,dt,0.3,0.4286,12.0)
    ce=af.compute_band_energies(y,sr,0.3,0.4286,20)
    env,hop=band_fn(y,sr)
    sys.path.pop(0)
    return pickle.dumps(([(k,v.tobytes()) for k,v in sorted(w.items())],E.tobytes(),dt,be.tobytes(),t0,ce.tobytes(),env.tobytes(),hop,c.tobytes()))
a=run(sys.argv[1],True); b=run(sys.argv[2],True); print("audio_features identical",a==b)
