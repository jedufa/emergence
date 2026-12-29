"""New balanced contests and rare tagged-mutant trials at the frozen point."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess
import tempfile
from pathlib import Path
from . import competition as c

check=c.g.check
HERE=c.m.HERE
POINT=dict(switch_512=48,errors_64=9)
BALANCED=range(49140512,49141024)
RARE=range(49150512,49158704)


def source(single,alt=False):
    code=c.source(POINT,alt)
    if not single:
        return code
    header,body=code.split('void branch(')
    edit=c.g.g.g.old.source.n.g.edit
    check(body.count('tables[x.focal?2:pair]')==2,'label edits')
    body=body.replace('tables[x.focal?2:pair]','tables[x.focal?pair:0]')
    body=edit(body,'initial[j].focal=j<N/2;', 'initial[j].focal=j==0;')
    body=edit(body,'int pair:{0,1,2}','int pair:{0,2}')
    body=edit(body,'focal==N/2+', 'focal==1+')
    body=edit(body,'live=N-int(free.size());','''live=N-int(free.size());
            int count=1+focal_born-focal_died-focal_out;
            assert(count>=0 && count<=live);
            if(!count || count>=16) { ++tick; break; }''')
    return header+'void branch('+body


def one(single,alt):
    ids=RARE if single else BALANCED
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'test.cpp'
        path.write_text(source(single,alt))
        exe=c.g.g.g.old.BASE.build(path.parent,alt,path)
        return subprocess.check_output([exe,str(ids.start),str(ids.stop)])


def generate(single):
    with ThreadPoolExecutor(2) as pool:
        a,b=list(pool.map(lambda alt:one(single,alt),(False,True)))
    check(a==b,'build mismatch')
    return a.decode('ascii')


def validate(x,single):
    total=x['focal']+x['other']
    size=1 if single else 128
    tick=x['ticks']
    done=not x['focal'] or x['focal']>=16
    check(0<=total<=256 and 1<=tick<=8192 and (tick==8192 or (done if single else not total)),
          'stop rule')
    check(1<=x['choices']//tick<=256 and x['choices']<=tick*256,'time')
    check(x['focal']==size+x['focal_births']-x['focal_deaths']-x['focal_displaced'],'label')
    check(total==256+x['births']-x['deaths']-x['displaced'],'head count')
    check(all(0<=x['focal_'+k]<=x[k] for k in ('births','deaths','displaced','energy')),'tag total')
    check(x['bad']<=x['takes']<=x['choices'] and
          max(x['flips'],x['shocks'])<=x['choices']-x['gaps'],'observations')
    check(x['energy']==64*256 + 19*(x['takes']-x['bad'])-9*x['takes']-x['choices']+
          x['excess']-x['dropped'],'energy')
    for n,energy in [(x['focal'],x['focal_energy']),(x['other'],x['energy']-x['focal_energy'])]:
        check(n<=energy<=127*n,'storage')


def analyze(raw,single):
    ids=RARE if single else BALANCED
    pairs=(0,2) if single else (0,1,2)
    rows={p:[] for p in pairs}
    data=iter(raw.splitlines())
    for i in ids:
        for j in pairs:
            row=dict(zip(c.g.FIELDS,map(int,next(data).split()),strict=True))
            check((row['arena'],row['regime'],row['rival'])==(i,1,j),'assignment')
            check(min(row.values())>=0,'negative')
            validate(row,single)
            rows[j].append(row)
    check(next(data,None) is None,'extra')
    out=dict(arenas=len(ids),assignments=len(ids)*len(pairs),sha256=sha256(raw.encode()).hexdigest(),
             decisions=sum(x['choices'] for a in rows.values() for x in a))
    if single:
        for name,j in [('child',2),('parent',0)]:
            out[name]=dict(established=sum(x['focal']>=16 for x in rows[j]),
                           lost=sum(x['focal']==0 for x in rows[j]),
                           censored=sum(0<x['focal']<16 for x in rows[j]),
                           empty=sum(x['focal']+x['other']==0 for x in rows[j]))
        out['sign']=c.m.r.compare([int(x['focal']>=16)-int(y['focal']>=16)
                                    for x,y in zip(rows[2],rows[0],strict=True)])
    else:
        for j,k in enumerate(c.g.RIVALS):
            out[k]=c.m.r.compare([x['focal']-x['other'] for x in rows[j]])
    return out


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--replay',action='store_true')
    args=cli.parse_args()
    for single,name in ((True,'rare'),(False,'retake')):
        files=[HERE/(name+str(j)+'.txt') for j in range(2 if single else 1)]
        if args.write or args.replay:
            raw=generate(single)
            lines=raw.splitlines(keepends=True)
            width=len(lines)//len(files)
            for i,f in enumerate(files):
                c.m.r.save(f,''.join(lines[i*width:(i+1)*width]),args.write)
        result=analyze(''.join(f.read_text() for f in files),single)
        c.m.r.save(HERE/(name+'.json'),result,args.write)
        print(name,result,flush=True)
