"""usage (from the work folder with syn/*.wav): python grid_pipeline_cmp.py ROOT out.json - runs most functions of lib.beatgrid.grid_pipeline
on the synthetic tracks + random fake sections; compare ref vs new with cmp. Handles both old/new function names via getattr."""
import sys,json,copy
root,outp=sys.argv[1:3]; sys.path.insert(0,root)
import numpy as np
from lib.beatgrid import grid_pipeline as G
def fn(*names):
    for n in names:
        if hasattr(G,n): return getattr(G,n)
rng=np.random.default_rng(11); out=[]
def J(x): return json.loads(json.dumps(x,default=lambda o: o.tolist() if hasattr(o,'tolist') else str(o)))
add_nov=fn('add_novelty','add_nov')
for name,bpm in (('a140',140.0),('b174',174.0),('c150',150.0)):
    wav=f'syn/{name}.wav'
    ev=G.get_events(wav,cache=False); out.append({k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in ev.items() if k in ('dur','bias','npairs','nk','ns')})
    out.append(add_nov(ev,wav)); out.append(G.add_bass(ev,wav))
    blocks=G.block_scans(ev); out.append(J([{k:v for k,v in b.items()} for b in blocks]))
    raw=G.find_sections(blocks); out.append(J(raw))
    fits=[G.fit_section(ev,s) for s in raw]; out.append(J(fits))
    fits=G.fix_rekordbox_ratio(ev,raw,fits,bpm); out.append(J(fits))
    fits=G.fix_whole_ratio(ev,raw,fits); fits=G.drop_ghost_tail(ev,fits); fits=G.fix_rekordbox_near(ev,fits,bpm)
    fits=G.clean_sections(ev,raw,fits); out.append(J(fits))
    for f in fits:
        if f is None: continue
        s=copy.deepcopy(f)
        out.append(J(G.parity_scores(ev,s))); out.append(G.bass_parity(ev,s,s['anchor_s'])); out.append(G.lattice_kicks(ev,s))
        out.append(J(G.phase_peaks(ev,s))); out.append(J(G.phase_fix(ev,copy.deepcopy(s)))); out.append(J(G.snare_override(ev,copy.deepcopy(s))))
        s=G.fix_parity(ev,s,first=True); out.append(J(s))
        s=G.select_phase(ev,s); out.append(J(s))
        s=G.refine_anchor(ev,s); s=G.fine_adjust(ev,s); out.append(J(s))
        out.append(J(G.downbeat_scores(ev,s,s['anchor_s']))); out.append(J(G.pick_downbeat_rule(ev,s,s['anchor_s']))); out.append(J(G.pick_downbeat(ev,s,s['anchor_s'])))
        out.append(G.same_grid(s,f)); out.append(G.section_start_s(ev,s,0.0))
        built=G.build_grid([s],12.5,ev['dur'],ev); out.append(J(built[:20])); out.append(len(built))
        out.append(J(G.dry_compare(built,[(b,t,ms+3) for b,t,ms in built[:50]])))
        out.append(J(G.assess(ev,[s],ev['dur'])))
        mode_,_,_=G.analyze(wav,cache=False)['sections'][0]['bpm'],0,0; out.append(mode_)
    out.append(J(G.forced_rekordbox_section(ev,bpm)))
    out.append(J(G.residual_mode(rng.normal(0,5,200),rng.random(200))))
# random section lists for the drop_* functions
for trial in range(5):
    keep=[]
    for i in range(4):
        st=float(rng.random()*100); bp=float(rng.choice([120,130,160,173.5,160.2])); keep.append((dict(start=st,end=st+60,bpms=[bp],blocks=[]),dict(start_s=st,end_s=st+float(rng.random()*90)+10,bpm=bp,rms_ms=float(rng.random()*6),n_inl=int(rng.integers(5,60)),anchor_s=float(rng.random()),period_s=60/bp)))
    out.append(J(G.drop_overlapping(keep))); out.append(J(G.drop_harmonic(keep)))
    out.append(J(G.assess(None,[k[1] for k in keep],200.0)))
out.append(J(G.container_offset_ms(dict(codec='mp3',start_time=0.0),dict(ms=25.1,corr=0.9,runner_up=0.1))))
out.append(J(G.container_offset_ms(dict(codec='aac',start_time=0.047),None)))
out.append(J(G.probe_header('syn/a140.wav')))
heights=rng.random(1500)*31; sr=44100; x=(rng.random(sr*12)-0.5).astype(np.float32)
out.append(J(G.measure_waveform_offset(heights,x,sr)))
json.dump(out,open(outp,'w'),sort_keys=True,default=str)
