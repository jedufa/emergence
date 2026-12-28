"""Small command-driven adapter to the historical W32 CPU experiment."""
from __future__ import annotations
import csv, hashlib, json, os, subprocess, tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
HEADER=json.loads((HERE/'columns.json').read_text())
NATIVE=HERE/'native'
ENTRY=NATIVE/'examples/research/duet/experience/filters/vote.cpp'
FLAGS=['-std=c++20','-O3','-fno-strict-aliasing','-DDUET_UNITS=2']
MODES=['intact','mute','reverse','shift','shift+mute','shift+reverse',
       'withdraw mute pair','withdraw reverse pair','hide third reading']

def require(condition,reason):
    if not condition: raise ValueError(reason)

def sha(b): return hashlib.sha256(b).hexdigest()

def encode(x): return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()

def identity():
    files=[*NATIVE.rglob('*'), HERE/'engine.py', HERE/'origins.csv', HERE/'columns.json']
    return sha(encode({str(f.relative_to(HERE)):sha(f.read_bytes()) for f in sorted(files) if f.is_file()}))

def build(exe):
    subprocess.run(['g++',*FLAGS,str(ENTRY),'-o',str(exe)],check=True)

def origins():
    with (HERE/'origins.csv').open() as f:
        rows=list(csv.DictReader(f))
    out={int(r['seed']):r for r in rows}
    require(len(out)==len(rows)==512,'incomplete or duplicated source panel')
    for s,r in out.items():
        alive,c,end=map(int,(r['alive57600'],r['carriers'],r['alive72000']))
        require(0<=c<=alive<=512 and 0<=end<=512 and (alive or not end),'impossible cohort')
        require(int(r['pattern_flag'])==int(alive>0 and 3*c>=alive),'inconsistent forecast')
    return out

def decode(line,origin):
    v=next(csv.reader([line]))
    return dict(zip(HEADER,[*v[:9],origin['source_sha256'],origin['prefix'],*v[9:]],strict=True))

def verify_source(lines,origin,folder):
    for f,k in [('prefix','prefix'),('source','source_sha256')]:
        require(sha((folder/f).read_bytes())==origin[k],f'{f} digest mismatch')
    tape=[decode(line,origin) for line in lines]
    sample=[{k:v for k,v in row.items() if k in HEADER[10:]} for row in tape]
    require(len(tape)==24 and sha(encode(sample))==origin['development_sha256'],'development rows changed')
    require(tape[-1]['active']==origin['alive57600'],'entry census changed')
    return tape

def validate(record,origin,field,mode):
    seed=int(origin['seed'])
    require((record['seed'],record['field'],record['mode'])==(seed,field,mode),'request mismatch')
    rows=record['rows']
    require(len(rows)==4,'truncated branch')
    t=57600
    active=int(origin['alive57600'])
    for i,r in enumerate(rows,1):
        require(r.keys()==set(HEADER),'unexpected columns')
        for k,v in dict(field=field,seed=seed,mode=mode,arm='pool128',part=i,start=t,
                        duration=2400,prefix=origin['prefix'],source_sha256=origin['source_sha256'],
                        phase='third' if mode else 'hard').items():
            require(r[k]==str(v),f'{k} mismatch')
        ticks,n,decisions=int(r['ticks']),int(r['active']),int(r['decisions'])
        require(0<=n<=512 and 0<=ticks<=3600 and (ticks==3600 or n==0),'length or population')
        require((active>0)==(ticks>0) and (active>0 or n==0) and decisions==int(r['checked']) and
                0<=decisions<=512*ticks,'timeline or accounting')
        require(int(r['births'])==sum(int(r[k]) for k in ('resting','mixed','gathering')),'birth counts')
        if not mode or (mode in (6,7) and i>1): require(int(r['altered'])==0,'unintended scoring change')
        active=n
        t+=ticks
    return record

def atomic(path,data):
    temp=path.with_suffix('.partial')
    with temp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)

class Worker:
    """One reconstructed population kept in memory. All challenges start from a deep copy."""
    def __init__(self,exe,origin):
        self.origin=origin
        self.work=tempfile.TemporaryDirectory()
        tmp=Path(self.work.name)
        self.p=subprocess.Popen([exe,tmp/'prefix',tmp/'source'],text=True,stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,bufsize=1)
        try:
            self.send(origin['seed'])
            lines=[self.p.stdout.readline() for _ in range(24)]
            require(self.p.stdout.readline().strip()=='READY','native startup failed')
            self.tape=verify_source(lines,origin,tmp)
        except BaseException:
            self.close()
            raise

    def send(self,s):
        self.p.stdin.write(s+'\n')
        self.p.stdin.flush()

    def run(self,field,mode):
        require(0<field<2**32 and 0<=mode<len(MODES),'unsupported request')
        self.send(f'{field} {mode}')
        rows=[decode(self.p.stdout.readline(),self.origin) for _ in range(4)]
        rec=dict(seed=int(self.origin['seed']),field=field,mode=mode,rows=rows)
        return validate(rec,self.origin,field,mode)

    def close(self):
        try:
            self.p.stdin.close()
            try: self.p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.p.kill()
                self.p.wait()
        finally:
            self.p.stdout.close()
            self.work.cleanup()
