"""One fixed magnitude-aware scoring counterfactual on the late census."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from examples.research.duet.autopilot.lifetime.longitudinal import run as late
from examples.research.duet.experience.duplication.delay.run import save
p=late.p
HERE=Path(__file__).resolve().parent


def truncate(n,d):
    return (abs(n)//d)*(1 if n>=0 else -1)


def report():
    raw=(late.HERE/'data/main.jsonl').read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()]
    late.check([r['seed'] for r in rows]==late.early.seeds(),'assignment drift')
    counts={(s,g):[0,0,0,0] for s in range(3) for g in p.GAPS}
    cases=[]
    for row in rows:
        late.audit(row,row['seed'])
        cap=row['capture']
        if not cap or not int(cap['width']):
            continue
        e=dict(cap,seed=str(row['seed']))
        strands,n,pre,h,base,gain=p.decode(e)
        def gene(k): return sum(s[k] for s in strands if k<len(s))
        def evaluate(state):
            scalar=[truncate(x*gain,1023) for x in state]
            score=[sum(scalar[i]*gene(p.OFFSETS[i]+2+k) for i in range(n)) for k in range(7)]
            total=[a+b for a,b in zip(score,base)]
            return score,total.index(max(total))
        for seq in range(3):
            for output,flags in p.oracle(e,seq):
                if output[2]!=0: continue
                gap=output[3]; a=output[4:4+n]; b=output[4+n:4+2*n]
                x,ax=evaluate(a); y,ay=evaluate(b)
                for i,v in enumerate((flags[1],flags[2],x!=y,ax!=ay)):
                    counts[seq,gap][i]+=v
                if gap==64 and seq==2 and (x!=y or flags[0]):
                    cases.append(dict(seed=row['seed'],agent=cap['agent'],state_a=a,state_b=b,
                                      magnitude_a=x,magnitude_b=y,winner_a=ax,winner_b=ay))
    return dict(assigned=len(rows),scope='private fixed normalized magnitude counterfactual only',
                source_sha256=sha256(raw).hexdigest(),
                counts=[dict(sequence=p.SEQUENCES[s],gap=g,sign_score=v[0],sign_action=v[1],
                             magnitude_score=v[2],magnitude_action=v[3]) for (s,g),v in sorted(counts.items())],
                bounded64_cases=cases)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    text=(json.dumps(report(),indent=2,sort_keys=True)+'\n').encode()
    if args.record: save(HERE/'summary.json',text)
    elif (HERE/'summary.json').exists(): assert text==(HERE/'summary.json').read_bytes()
    print(text.decode(),end='')
