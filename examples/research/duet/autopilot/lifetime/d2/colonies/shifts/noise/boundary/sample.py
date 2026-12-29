"""Full trajectory replays of selected original chunks after correcting the handoff."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
from .check import n,l,check


def run():
    report={}
    for module,starts,width in ((l,[9000000,9000256,9000408],8),
                                (n,[8000000,8000256,8000508],4)):
        with tempfile.TemporaryDirectory() as work:
            source=Path(work)/'alt.cpp'
            source.write_text(module.driver(True))
            exe=n.g.base.build(Path(work),True,source)
            def one(i):
                raw=subprocess.check_output([exe,str(i),str(i+width)])
                check(raw==(module.HERE/'ledger'/f'{i}.txt').read_bytes(),'replay diverged')
                return dict(first=i,assignments=width,lines=len(raw.splitlines()),
                            sha256=sha256(raw).hexdigest())
            with ThreadPoolExecutor(max_workers=2) as pool:
                report[module.START]=list(pool.map(one,starts))
    return report


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
