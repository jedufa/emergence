"""Audit all selected recurrence witnesses through identical longer histories."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
import subprocess
import tempfile
import json
from examples.research.duet.experience.duplication.recurrence import analyze as old, stress

HERE=Path(__file__).resolve().parent
DATA=old.r.HERE/'data'
GAPS=(0,1,6,18,19,20,32,64)
REGIMES=('self','diagonal-disabled','both-reset')
SEQUENCES=('constant','alternating','bounded')
OFFSETS=(0,10,22,36,52,70,90)


def inputs(e, seq):
    h=list(map(int,e['oldest_first'].split()))
    rng=Random(int(e['seed'])*73+2)
    if seq==0:
        return [h[-1]]*64
    if seq==1:
        return [h[-1-i%2] for i in range(64)]
    return [max(-1023,min(1023,h[-1]+rng.randrange(-4,5))) for _ in range(64)]


def decode(e):
    def vec(k): return list(map(int,e[k].split()))
    strands=[vec(k+'_strand') for k in ('first','second')]
    n=OFFSETS.index(max(map(len,strands)))
    return strands,n,vec('prefix'),vec('oldest_first'),vec('native_scores'),int(e['gain'])


def oracle(e,seq):
    strands,n,prefix,h,base,gain=decode(e)
    def gene(k): return sum(s[k] for s in strands if k<len(s))
    def sign(v): return int(v>0)-int(v<0)
    def enhance(values):
        return [gain*sum(sign(values[i])*gene(OFFSETS[i]+2+k) for i in range(n)) for k in range(7)]
    def step(state,value,loop):
        return [max(-1023,min(1023,sign(gene(OFFSETS[i]))*value+
                   sum(sign(gene(OFFSETS[i]+9+2*j))*state[j] for j in range(i+int(loop)))))
                for i in range(n)]
    for regime in range(3):
        a,b=prefix.copy(),prefix.copy()
        for k,value in enumerate(h):
            a=step(a,value,regime!=1)
            b=step(b,h[1] if k==0 else value,regime!=1)
        if regime==2:
            a=b=[0]*n
        stream=inputs(e,seq)
        for gap in range(65):
            if gap:
                a=step(a,stream[gap-1],regime!=1)
                b=step(b,stream[gap-1],regime!=1)
            if gap not in GAPS:
                continue
            v,w=enhance(a),enhance(b)
            x,y=[i+j for i,j in zip(base,v)],[i+j for i,j in zip(base,w)]
            u,z=x.index(max(x)),y.index(max(y))
            if regime==1 and gap>=6 or regime==2:
                old.check(a==b and v==w and u==z,'control did not converge')
            if regime==0 and gap==0:
                old.check(a==list(map(int,e['factual_hidden'].split())) and
                          b==list(map(int,e['altered_hidden'].split())) and
                          u==int(e['actual']) and z==int(e['alternative']),'archived witness drift')
            yield [int(e['seed']),seq,regime,gap,*a,*b,*v,*w,u,z], (a!=b,v!=w,u!=z)


def run():
    old.validate(DATA,old.r.source.HERE/'data')
    records=old.read(DATA/'witnesses.csv')
    old.check(len(records)==63,'unexpected witness count')
    payload, expected, census = [], [], {}
    for e in records:
        strands,n,prefix,h,base,gain=decode(e)
        for seq in range(3):
            payload.append(' '.join(map(str,[e['seed'],*(OFFSETS.index(len(s)) for s in strands),
                           gain,seq,*strands[0],*strands[1],*prefix,*h,*base,*inputs(e,seq)])))
            for row,flags in oracle(e,seq):
                expected.append(','.join(map(str,row)))
                k=tuple(row[1:4])
                current=census.setdefault(k,[0,0,0])
                for i,flag in enumerate(flags):
                    current[i]+=flag
    text='\n'.join(payload)+'\n'
    expected='\n'.join(expected)+'\n'
    for mode in ('main','alt'):
        with tempfile.TemporaryDirectory() as tmp:
            exe=stress.driver.old.opening.build(Path(tmp),mode,HERE/'persistence.cpp',
                                               customize=stress.customize)
            got=subprocess.check_output([exe],input=text,text=True)
            old.check(got==expected,'native/Python mismatch '+mode)
    return dict(witnesses=len(records),records=len(expected.splitlines()),
                witness_sha256=sha256((DATA/'witnesses.csv').read_bytes()).hexdigest(),
                raw_sha256=sha256(expected.encode()).hexdigest(),builds=['main','alt','python'],
                scope='selected action-change witnesses; synthetic identical future inputs, frozen base scores; not learning',
                counts=[dict(sequence=SEQUENCES[s],regime=REGIMES[r],gap=g,hidden=v[0],score=v[1],action=v[2])
                        for (s,r,g),v in sorted(census.items())])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    output=json.dumps(run(),indent=2,sort_keys=True)+'\n'
    if args.record:
        with (HERE/'persistence.json').open('x') as out:
            out.write(output)
    elif (HERE/'persistence.json').exists():
        old.check(output==(HERE/'persistence.json').read_text(),'stored result mismatch')
    print(output,end='')
