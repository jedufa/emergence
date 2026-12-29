"""Transfer every occupied interrupted mutation draw to all four W32 test bodies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
from ..physical import native as base
from . import experiment as x

e, check, HERE = base.e, base.check, x.HERE


@lru_cache(maxsize=1)
def subjects():
    result = [(i,r['draw']) for (i,g,m),r in x.records().items() if g==m==1 and r['live']]
    check(len(result)==32,'transfer sample')
    return result


def message(archive):
    items=[archive['seed'],int(archive['capture']['agent']),len(subjects())]
    for i,genome in subjects():
        items.extend([i,genome])
        for schedule in x.SCHEDULES:
            tape=list(x.offers(i,schedule))
            items.append(len(tape))
            for phase,_,cue,other,end in tape:
                items.extend([cue,other,int(phase==1),int(end)])
    return (' '.join(map(str,items))+'\n').encode()


def build(root, mode, stamps, readout=HERE/'transplant.cpp'):
    def patch(cu, header, directory, alternate):
        base.ref.patch('8')(cu,header,directory,alternate)
        check(e.source_hash(root/mode)==stamps['8_'+mode], 'historical source drift')
        src=directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        table=(HERE.parent/'interrupt/readout.cpp').read_text().split('void run(')[0]+'}\n'
        src.write_text(e.opening.replace(src,src.read_text(),'#include "../reference/relay.cpp"',
                                         table+readout.read_text()))
    return e.opening.build(root,mode,e.HERE/'probe.cpp',customize=patch)


def collect(exe, archive, request=message):
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        path=Path(tmp)/'frame'
        child=subprocess.run([exe,path],input=request(archive),capture_output=True,timeout=420)
        if child.returncode:
            raise RuntimeError(child.stderr[-500:].decode())
        hashes=[e.digest(path.with_suffix(k).read_bytes()) for k in ('.entry','.entry.prior')]
        raw=(' '.join(hashes)+'\n').encode()+child.stdout
        base.verify(raw,archive)
        return raw


def receipt(sources,archives,hashes):
    check(len(sources)==len(set(sources.values()))==2 and len(hashes)==4,'coverage')
    return dict(archives=hashes, sources=sources, founder_csv=x.PIN,
                schedule_sha256=e.digest(b''.join(map(message,archives))),
                plan_sha256=e.digest((HERE/'TRANSFER.md').read_bytes()))


def observe(work, request=message, readout=HERE/'transplant.cpp', record=receipt):
    work=base.private(work,True)
    anchors,stamps=base.anchors()
    sources,hashes={},[]
    for mode in ('main','alt'):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            exe=build(Path(tmp),mode,stamps,readout)
            sources[mode]=e.source_hash(exe)
            with ThreadPoolExecutor(max_workers=2) as pool:
                for i,raw in enumerate(pool.map(lambda row:collect(exe,row,request),anchors)):
                    path=work/f'{i}.trace'
                    if mode=='main':
                        base.write(path,raw)
                        hashes.append(e.digest(raw))
                    else:
                        check(path.read_bytes()==raw,'native disagreement')
                    print(mode,i+1,len(raw),flush=True)
    base.write(work/'receipt.json',e.emit(record(sources,anchors,hashes)))


def archives(work, record=receipt):
    work=base.private(work)
    inputs,_=base.anchors()
    meta=json.loads((work/'receipt.json').read_bytes())
    hashes=[e.digest((work/f'{i}.trace').read_bytes()) for i in range(len(inputs))]
    check(meta==record(meta['sources'],inputs,hashes),'receipt mismatch')
    return meta,inputs


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    observe(cli.parse_args().work)
