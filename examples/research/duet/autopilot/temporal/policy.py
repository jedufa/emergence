"""Finite conditional program. All probes are paired by origin and native food field."""
from hashlib import sha256
LENGTHS=(64,128,256,512,1024,2048)
CONTROL={'intact':('intact',0,14400,3),'full':('full',0,14400,3),'independent':('pulse',0,14400,3)}
CHALLENGE={'early512':('pulse',0,512,3),'late512':('pulse',3600,4112,3),'fourth':('pulse',0,512,4)}
def select(rows,limit=8):
    candidates=[x['seed'] for x in rows if x['living'] and x['end'] and not x['restricted']]
    return sorted(candidates,key=lambda s:sha256(f'time-loss:{s}'.encode()).digest())[:limit]

def opening(data):
    return {n:data[f'early{n}'] for n in LENGTHS if f'early{n}' in data}

def next_time(data):
    obs=opening(data)
    if 512 not in obs: raise ValueError('initial probe required')
    h=bool(obs[512]['end'])
    direction=1 if h else -1
    crossed=False
    i=LENGTHS.index(512)
    while True:
        i+=direction
        if not 0<=i<len(LENGTHS): return None
        n=LENGTHS[i]
        if n not in obs: return (f'early{n}',('pulse',0,n,3))
        if crossed: return None
        if bool(obs[n]['end'])!=h: crossed=True

def interpretation(data):
    early=opening(data)
    lived=[t for t,v in early.items() if v['end']]
    died=[t for t,v in early.items() if not v['end']]
    low=[t for t in died if early[t]['release']>0]
    reversed_pairs=[(a,b) for a in died for b in lived if a<b]
    changed=bool(data['early512']['end'])!=bool(data['late512']['end'])
    control_failure=not data['fourth']['end']
    messages=[]
    if reversed_pairs: messages.append('A longer loss had a survivor where a shorter loss did not. Test field dependence before using any cutoff.')
    if control_failure: messages.append('The neighboring lag control also failed. Investigate specificity and different exposure counts.')
    if changed: messages.append('Equal duration gave different outcomes. Repeat both timings in fresh matched fields.')
    if low: messages.append('Some branches were alive at restoration but later died. Locate the demographic bottleneck.')
    if not messages: messages.append('No unresolved screening criterion fired. Retain the trajectory for coverage audits.')
    return dict(surviving_durations=lived,fatal_durations=died,alive_at_restoration_then_lost=low,
                longer_rescues=[list(x) for x in reversed_pairs],timing_changed=changed,
                fourth_failed=control_failure,questions=messages)
