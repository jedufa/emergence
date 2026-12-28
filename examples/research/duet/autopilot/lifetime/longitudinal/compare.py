"""Offline cross-time receipt check; no simulation or selection."""
import json
from pathlib import Path
from .run import early, HERE, audit
def main():
    a=[json.loads(line) for line in (early.HERE/'data/main.jsonl').read_bytes().splitlines()]
    b=[json.loads(line) for line in (HERE/'data/main.jsonl').read_bytes().splitlines()]
    if [r['seed'] for r in a]!=[r['seed'] for r in b] or len(a)!=256:
        raise ValueError('assignment mismatch')
    lost=0
    for x,y in zip(a,b,strict=True):
        early.audit(x,x['seed']);audit(y,y['seed'])
        if x['ticks']<2383:
            if any(x[k]!=y[k] for k in ('ticks','decisions','births','end_active','frame_sha256','prior_sha256')):
                raise ValueError('early extinct receipt drift')
            lost+=1
    print(json.dumps(dict(assigned=len(a),early_extinct_exact=lost)))
if __name__=='__main__': main()
