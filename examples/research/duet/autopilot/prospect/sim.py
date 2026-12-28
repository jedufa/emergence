"""Fresh starts and interventions. The study inputs are recorded before the challenge."""
from __future__ import annotations
import csv, json, os, subprocess, tempfile, zlib
from pathlib import Path
from .build import ROOT,sha,source_id
from baseline.engine import HEADER, MODES, atomic, encode, require, validate, decode

CENSUS='living prior curve gap carriers rise fall both only_prior only_gap mixed'.split()
KEYS=HEADER[10:]

def verify(start):
    seed=start['seed']
    tape=start['development']
    c=start['census']
    require(len(tape)==24 and set(CENSUS)==set(c),'incomplete entry')
    require(all(0<=v<=c['living']<=512 for v in c.values()),'census counts')
    require(max(c['prior'],c['curve'],c['gap'])<=c['carriers']<=c['prior']+c['curve']+c['gap']
            and c['both']<=min(c['rise'],c['fall']) and c['rise']+c['fall']-c['both']<=c['gap'],'impulse counts')
    alive=256
    t=0
    for part,r in enumerate(tape,1):
        require(r.keys()==set(KEYS) and r['prefix']==start['prefix'] and r['seed']==str(seed)
                and r['phase']=='source' and r['arm']=='pool128' and r['duration']=='2400'
                and int(r['start'])==t and int(r['part'])==part,'development identity')
        ticks,dec,n,b=map(int,(r['ticks'],r['decisions'],r['active'],r['births']))
        require(bool(alive)==bool(ticks) and (not n or ticks==2400) and 0<=ticks<=2400 and
                0<=n<=min(alive+b,512) and ticks<=dec<=512*ticks and int(r['checked'])==dec and
                0<=b<=dec//2 and b==sum(int(r[k]) for k in ('resting','mixed','gathering')),'development demographics')
        require(int(r['billed'])==int(r['paid']) and int(r['checks'])==int(r['audited']),'cost or audit accounting')
        t+=ticks
        alive=n
    require(alive==c['living'] and bool(alive)==bool(start['source_sha256']),'entry mismatch')
    require(sha(encode(tape))==start['development_sha256'],'development checksum')

def summary(s):
    tape=s['development']
    c=s['census']
    def sum3(k): return sum(int(x[k]) for x in tape[-3:])
    num=sum3('favors')-sum3('avoids')
    den=sum3('probes')
    return dict(seed=s['seed'],**c,response_n=num,response_d=den,
                forecast=int(3*c['carriers']>=c['living']) if c['living'] else None,
                behavioral=int(den>0 and 4*num>=den) if c['living'] else None,
                dev_ticks=sum(int(r['ticks']) for r in tape),dev_decisions=sum(int(r['decisions']) for r in tape),
                opening_alive=int(tape[0]['active']),ordinary_alive=int(tape[1]['active']))

def meta(start):
    return dict(seed=str(start['seed']),alive57600=str(start['census']['living']),prefix=start['prefix'],
                source_sha256=start['source_sha256'],development_sha256=start['development_sha256'])

def verify_arm(r,s,field,m):
    require(s['census']['living'] and 0<=m<=8 and 0<field<2**32,'invalid challenge')
    validate(r,meta(s),field,m)
    c=s['census']
    j=c['rise']+c['fall']-c['both']
    for row in r['rows']:
        require([int(row[k]) for k in ('gap','with_rise','with_fall','joint')]==[c['gap'],c['rise'],c['fall'],j],
                'two feature classifiers disagree')
        require(int(row['decisions'])>=int(row['ticks']) and int(row['paid'])==int(row['billed']),'impossible activity')
    return r

def brief(r):
    rows=r['rows']
    return dict(field=r['field'],mode=r['mode'],end=int(rows[-1]['active']),
                ticks=sum(int(z['ticks']) for z in rows),decisions=sum(int(z['decisions']) for z in rows),
                altered=sum(int(z['altered']) for z in rows),active=[int(z['active']) for z in rows])

class Session:
    def __init__(self,exe,seed):
        self.exe,self.seed=exe,seed
    def __enter__(self):
        require(type(self.seed) is int and 0<self.seed<2**32,'bad seed')
        self.folder=tempfile.TemporaryDirectory()
        tmp=Path(self.folder.name)
        self.p=subprocess.Popen([self.exe,tmp/'prefix',tmp/'source'],text=True,stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,stderr=subprocess.PIPE,bufsize=1)
        try:
            self.send(str(self.seed))
            lines=[self.line() for _ in range(24)]
            head,*values=self.line().split(',')
            flag=self.line()
            require(head=='CENSUS' and flag in ('READY','EXTINCT'),'bad census')
            c=dict(zip(CENSUS,map(int,values),strict=True))
            require(bool(c['living'])==(flag=='READY'),'bad native entry flag')
            s=dict(seed=self.seed,census=c,prefix=sha((tmp/'prefix').read_bytes()),
                   source_sha256=sha((tmp/'source').read_bytes()) if c['living'] else '')
            rows=[decode(l,s) for l in lines]
            s['development']=[{k:r[k] for k in KEYS} for r in rows]
            s['development_sha256']=sha(encode(s['development']))
            verify(s)
            self.start=s
            return self
        except BaseException:
            self.close()
            raise
    def send(self,s):
        self.p.stdin.write(s+'\n')
        self.p.stdin.flush()
    def line(self):
        line=self.p.stdout.readline().strip()
        if not line:
            error=self.p.stderr.read()[-500:]
            raise RuntimeError(f'native error at {self.seed} {error}')
        return line
    def branch(self,field,m):
        require(self.start['census']['living'] and type(field)==type(m)==int and 0<field<2**32 and 0<=m<=8,'invalid request')
        self.send(f'{field} {m}')
        rows=[decode(self.line(),self.start) for _ in range(4)]
        return verify_arm(dict(seed=self.seed,field=field,mode=m,rows=rows),self.start,field,m)
    def close(self):
        try:
            self.p.stdin.close()
            try: self.p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        finally:
            self.p.stdout.close()
            self.p.stderr.close()
            self.folder.cleanup()
    def __exit__(self,typ,val,tb):
        self.close()
        if typ is None: require(self.p.returncode==0,'native exit code')

def write_data(path,record):
    raw=encode(record)
    atomic(path,zlib.compress(raw,6))
    return sha(raw)
def read_data(path):
    d=zlib.decompressobj()
    raw=d.decompress(path.read_bytes())
    require(d.eof and not d.unused_data and not d.unconsumed_tail,'broken record')
    obj=json.loads(raw)
    require(encode(obj)==raw,'noncanonical record')
    return obj

def control():
    from baseline.engine import origins
    base=origins()
    for seed in (4080000017,4082144908,4081451447):
        tmp=ROOT/'.build'
        lines=(tmp/f'{seed}.tsv').read_text().splitlines()
        s=dict(seed=seed,census=dict(zip(CENSUS,map(int,lines[24].split(',')[1:]),strict=True)),
               prefix=sha((tmp/f'{seed}.prefix').read_bytes()),
               source_sha256=sha((tmp/f'{seed}.source').read_bytes()) if lines[25]=='READY' else '')
        s['development']=[{k:r[k] for k in KEYS} for r in (decode(l,s) for l in lines[:24])]
        s['development_sha256']=sha(encode(s['development']))
        verify(s)
        ref=base[seed]
        require(all(ref[k]==v for k,v in meta(s).items()) and s['census']['carriers']==int(ref['carriers']),'base drift')
        if s['census']['living']:
            for i,(f,m) in enumerate([(seed,0),(4060000011,8)]):
                r=dict(seed=seed,field=f,mode=m,rows=[decode(l,s) for l in lines[26+4*i:30+4*i]])
                verify_arm(r,s,f,m)
                if i: require(sha(encode(r))==json.loads((ROOT/'baseline/reference.json').read_text())[f'{seed}_{f}_{m}'],'arm drift')
                else: require(brief(r)['end']==int(ref['alive72000']),'survival drift')
        print(seed,'verified',summary(s))
if __name__=='__main__': control()
