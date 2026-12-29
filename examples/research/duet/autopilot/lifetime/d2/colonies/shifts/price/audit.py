"""Cross-check every selected raw table, tape and price against the semantic model."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from . import price as p


def check_scores():
    saved=(p.HERE/'results.json').read_bytes()
    record=json.loads(saved)
    cohort=p.sample()
    labels=cohort['labels']
    p.check({str(i):v for i,v in labels.items()}==record['labels'],'sample')
    genomes={}
    for path in sorted((p.g.HERE/'ledger').glob('*.txt')):
        for line in path.read_text().splitlines():
            if line.split(' ',4)[1:4]==['1','1','65536']:
                row=p.c.decode(line)
                if row['id'] in labels:
                    genomes[row['id']]=row['draw']
    p.check(genomes.keys()==labels.keys(),'incomplete genotype audit')
    digest=sha256()
    checked=0
    with TemporaryDirectory() as tmp:
        exe=Path(tmp)/'audit'
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',p.HERE/'audit.cpp','-o',exe],check=True)
        for key,rate in [('slow',1),('unpredictable',8)]:
            worlds=list(p.tapes(rate))
            packet=p.payload(worlds)
            p.check(sha256(packet).hexdigest()==record[key]['tapes'],'tape digest')
            words=[len(genomes),len(p.PRICES),len(worlds),*genomes.values()]
            for pair in p.PRICES:
                words.extend(pair)
            buf=(' '.join(map(str,words))+'\n').encode()+packet
            raw=subprocess.check_output([exe],input=buf)
            digest.update(raw)
            lines=iter(raw.splitlines())
            for i in genomes:
                for (h,w),point in zip(p.PRICES,record[key]['grid'],strict=True):
                    p.check((point['h16'],point['w'])==(h,w),'price')
                    actual=list(map(int,next(lines).split()))
                    p.check(actual==point['switch'][labels[i]],f'raw replay {i}, {key}, {h}, {w}')
                    checked+=len(worlds)
            p.check(next(lines,None) is None,'unexpected rows')
    return dict(results=sha256(saved).hexdigest(),replay=digest.hexdigest(),pools=len(genomes),
                distinct_genomes=len(set(genomes.values())),prices=len(p.PRICES),lives=checked)


if __name__=='__main__':
    print(json.dumps(check_scores(),sort_keys=True,indent=2))
