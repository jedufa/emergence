"""Intervene on parental blocks, the terminal coordinates and their individual votes."""
from itertools import product
import json
from . import rebuild as b

check, r = b.check, b.r


def transplant(rows, src, dest, base, index):
    changed = list(dest)
    changed[index] = src[index]
    return r.score(rows, changed, base)[1]


def masks(rows, src, dest, base):
    origin, goal, strict = r.score(rows, src, base)
    plain, old, baseline = r.score(rows, dest, base)
    check(old!=goal and strict and baseline,'noncontrast')
    w = rows[4][2]
    delta = (r.sign(src[4])-r.sign(dest[4]))*96
    out = []
    for mask in range(128):
        scores = [p+(weight*delta if mask>>j&1 else 0)
                  for j,(p,weight) in enumerate(zip(plain,w,strict=True))]
        check(scores==[origin[j] if mask>>j&1 else plain[j] for j in range(7)],
              'other row changed scores')
        best = scores.index(max(scores))
        if best==goal and scores.count(scores[best])==1:
            out.append(mask)
    return dict(count=len(out), minimal=[m for m in out if not any(k!=m and m&k==k for k in out)],
                required=[j for j in range(7) if all(m>>j&1 for m in out)],
                votes=out)


def generate():
    data = json.loads(r.source.SOURCE.read_bytes())
    pairs,donor = b.f.ancestry(data)
    trace = next(t[:b.TARGET] for i,_,t in r.histories() if i==b.UID)
    left,right = [pairs[donor[2*b.UID+s]//2] for s in (0,1)]
    other = {b.f.pair_key(key) for key in product(left,right)
             if b.f.pair_key(key)!=b.f.pair_key(pairs[b.UID])}
    check(len(other)==1,'ambiguous alternate')
    child,l,h,x = [r.decode(key) for key in (pairs[b.UID],left,right,other.pop())]
    check(len(l)==len(child)==5 and len(h)==len(x)==4 and
          all(a[:2]==s[:2] for a,s in zip(h,child[:4],strict=True))
          and l[4]==child[4], "parental blocks")
    match = b.replay(child,trace)
    check(match['joint'],'reference')
    study = {}
    for parent, first in [('left',l[:4]),('right',h)]:
        for keep in (0,1):
            rules = b.recombine(first+l[4:4+keep],child)
            result = b.replay(rules,trace)
            study[parent+'_'+str(keep)] = result
            if parent=='right' and keep:
                check(rules==child and result==match, 'reassembly')
    augmented = {k:b.replay(v+l[4:],trace) for k,v in [('right',h), ('other',x)]}
    controls = {k:b.replay(v,trace) for k,v in [('right',h), ('other',x)]}
    carry = {}
    for name,p,q in [('to_altered','state','altered_state'),('to_ordinary','altered_state','state')]:
        u,v = match[p],match[q]
        base = trace[-1][2]
        carry[name] = dict(winners=[transplant(child,u,v,base,i) for i in range(5)],
                           masks=masks(child,u,v,base))
    return dict(study=study, augmented=augmented, controls=controls, carry=carry,
                plan=r.source.e.digest((b.f.HERE/'BLOCKS.md').read_bytes()))


def verify(record=False):
    data = generate()
    body = (json.dumps(data,indent=2,sort_keys=True)+'\n').encode()
    path = b.f.HERE/'components.json'
    if record:
        with path.open('xb') as f:
            f.write(body)
    check(body == path.read_bytes(), 'component results changed')
    for section in ['study','controls','augmented']:
        for k,v in data[section].items():
            print(section,k,v['first_ordinary'],v['first_between'],v['response'],v['joint'])
    for k,v in data['carry'].items():
        x = v['masks']
        print(k,v['winners'],x['minimal'],x['required'],x['count'])


if __name__ == '__main__':
    cli = b.f.argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    verify(cli.parse_args().record)
