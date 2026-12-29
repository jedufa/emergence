"""Group contiguous evidence into 64-assignment files without changing one byte."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from .run import IDS
from ...census import check


def pack(records,target,n):
    check(n in (256,512),'assignment count')
    names=sorted(records.glob('*.txt'))
    check([f.name for f in names]==[f'{i}.txt' for i in IDS[:n:8]],'missing chunks')
    target.mkdir()
    original=sha256()
    grouped=sha256()
    for pos in range(0,len(names),8):
        chunk=names[pos:pos+8]
        output=target/chunk[0].name
        with output.open('xb') as f:
            for path in chunk:
                data=path.read_bytes()
                original.update(data)
                f.write(data)
        check(output.stat().st_size<2000000,'file exceeds evidence budget')
        grouped.update(output.read_bytes())
    check(grouped.digest()==original.digest(),'byte mismatch')
    return original.hexdigest()


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('target',type=Path)
    p.add_argument('--n',type=int,choices=(256,512),default=512)
    x=p.parse_args()
    print(pack(x.source,x.target,x.n))
