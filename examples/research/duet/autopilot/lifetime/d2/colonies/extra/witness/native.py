"""One randomly drawn endpoint already known to perform the gap reversal."""
from pathlib import Path
import json
import sys
from ... import native as n, experiment as x
from .. import run as r
HERE=Path(__file__).parent
GAPS=(3,6,9)
ARMS=('full','two','clear','sham','hold','toggle','once')
DRAW=467577862810277985


def schedule(seed,gap,flips):
    # The unannounced switches are superimposed on the changes at pause ends.
    reverse=False
    for phase in range(3):
        if phase:
            reverse=not reverse
        for packet in range(4):
            def order(k):
                return n.e.digest(f'd2-gap-witness-v1/{seed}/{phase}/{packet}/{k}'.encode())
            for j,k in enumerate(sorted(range(4),key=order)):
                pos=4*packet+j
                cue=n.base.PAIRS[k][0]
                yield phase,pos,cue,int(reverse),0
                if pos==7:
                    for tick in range(gap):
                        yield phase,-1,0,int(reverse),int(tick==gap-1)
                    if flips:
                        reverse=not reverse


def request(archive):
    rec=json.loads((r.HERE/'mixed.json').read_bytes())['mixed']['65536']['active']
    x.check(rec['draws']=={'5000345':DRAW} and r.orientation(DRAW,1,(1,2,3,4,5))==-1,'draw drift')
    words=[archive['seed'],int(archive['capture']['agent']),DRAW]
    for gap in GAPS:
        for flip in range(2):
            rows=list(schedule(archive['seed'],gap,flip))
            words.append(len(rows))
            for _,_,cue,reverse,end in rows:
                words.extend((cue,reverse,end))
    return (' '.join(map(str,words))+'\n').encode()


def receipt(sources,archives,hashes):
    x.check(len(hashes)==4 and len(set(sources.values()))==2,'build count')
    return dict(sources=sources,traces=hashes,genome=str(DRAW),
        plan=n.e.digest((HERE/'PLAN.md').read_bytes()),
        schedule=n.e.digest(b''.join(map(request,archives))))


if __name__=='__main__':
    n.observe(Path(sys.argv[1]),request,HERE/'witness.cpp',receipt)
