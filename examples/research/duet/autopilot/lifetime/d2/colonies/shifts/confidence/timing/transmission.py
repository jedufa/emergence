"""Matched decomposition of behavior now and inheritance at each birth."""
from argparse import ArgumentParser
from . import lineages as r

HERE=r.f.HERE
ENDPOINTS=('present','terminal','births')


def effect(t,k):
    # First letter is resident expression, second immediate inheritance.
    rr,rc,cr,cc=[x[k] for x in t]
    out=dict(resident_keep=rr-cr,resident_clear=rc-cc,
             offspring_keep=rr-rc,offspring_clear=cr-cc,
             interaction=rr-rc-cr+cc,total=rr-cc)
    out.update(resident=(rr+rc-cr-cc)/2,offspring=(rr+cr-rc-cc)/2,
               excess=cr-rc)
    r.check(out['resident']+out['offspring']==rr-cc and
            out['offspring']-out['resident']==out['excess'],'decomposition')
    return out


def join(a,b):
    # In the off-diagonal file reset is still the functional resident edit.
    r.check(a[0]['id']==b[0]['id'],'unmatched future')
    t=[]
    for i in (0,2):
        quad=(a[i],b[i],b[i+1],a[i+1])
        for x,y in (quad[:2],quad[2:]):
            if not min(x['births'],y['births']):
                r.check(x==y,'prebirth divergence')
        t.append(quad)
    return t


def summary(pairs):
    out={}
    for endpoint in ENDPOINTS:
        groups=[[effect(t[j],endpoint) for t in pairs] for j in (0,1)]
        out[endpoint]={}
        for tag,values in zip(('between','after','between_minus_after'),
                              [*groups,[{k:x[k]-y[k] for k in x} for x,y in
                                          zip(*groups,strict=True)]],strict=True):
            out[endpoint][tag]={k:r.interval([v[k] for v in values]) for k in values[0]}
        out[endpoint]['means']={name:{key:sum(t[j][i][endpoint] for t in pairs)/len(pairs)
                                     for i,key in enumerate(('RR','RC','CR','CC'))}
                                for j,name in enumerate(r.ARMS)}
    out['no_birth_checks']=sum(not x[i]['births'] for t in pairs for x in t for i in (0,3))
    return out


def study(write=False):
    results={}
    for j,pool in enumerate(r.f.f.POOLS):
        blocks=[]
        hashes=[]
        for b in (0,1):
            a,x=r.block(j,b,HERE/'families')
            u,y=r.block(j,b,HERE/'crossed')
            blocks.append([join(t,v) for t,v in zip(a,u,strict=True)])
            hashes.append([x,y])
        results[str(pool)]=dict(digests=hashes,halves=[summary(z) for z in blocks],
                                combined=summary(blocks[0]+blocks[1]))
    r.f.f.r.save(HERE/'crossed'/'effects.json',results,write)
    return results


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--write',action='store_true')
    for key,obj in study(a.parse_args().write).items():
        print(key)
        for group in [*obj['halves'],obj['combined']]:
            c=group['present']['between_minus_after']
            print({k:round(c[k]['mean'],5) for k in ('resident','offspring','excess','total')})
