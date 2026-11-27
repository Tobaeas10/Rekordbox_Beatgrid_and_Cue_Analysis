import numpy as np, wave
sr=44100
def track(name,bpm,secs=60,seed=0):
    rng=np.random.default_rng(seed); n=int(sr*secs); y=np.zeros(n); beat=60/bpm
    def hit(t,sig):
        i=int(t*sr); m=min(len(sig),n-i)
        if m>0: y[i:i+m]+=sig[:m]
    tk=np.arange(int(.25*sr))/sr
    kick=np.sin(2*np.pi*(55+90*np.exp(-tk*40))*tk)*np.exp(-tk*14)
    sn=rng.standard_normal(int(.2*sr))*np.exp(-np.arange(int(.2*sr))/sr*25)*.5
    hh=rng.standard_normal(int(.05*sr))*np.exp(-np.arange(int(.05*sr))/sr*80)*.2
    t=0.37; k=0
    while t<secs-.3:
        if k%4 in (0,2): hit(t,kick)
        if k%4 in (1,3): hit(t,sn)
        hit(t+beat/2,hh); t+=beat; k+=1
    y=np.clip(y*.8,-1,1)
    with wave.open(f'syn/{name}.wav','wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((y*32767).astype('<i2').tobytes())
for i,(nm,b) in enumerate((('a140',140.),('b174',174.),('c150',150.))): track(nm,b,seed=i)
