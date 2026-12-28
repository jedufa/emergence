"""Audit the two physical controller copies from the first population to the endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from .. import measure as m
from ..witness.native import validate_work

HERE = Path(__file__).resolve().parent
n,check = m.n,m.check


def patch(cu, header, directory, alternate):
    n.customize(cu,header,directory,alternate)
    src=directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    code=src.read_text()
    for before,after in (
        ('    Levels member', '    #include "../retention/parentage/assembly/record.hpp"\n    Levels member'),
        ('        flow.open(base+".flow");','        flow.open(base+".flow"); start_scan(base);'),
        ('        if (frozen) transmit(z,j,a,b,bits);',
         '        emit_form(z,j,a,b,bits,frozen ? -1 : family[j].twin);\n'
         '        if (frozen) transmit(z,j,a,b,bits);'),
        ('    w.sample(z,"founders",0);', '    w.sample(z,"founders",0);\n'
         '    for (int j=0;j<kInitialPopulation;++j) w.emit_form(z,j,-1,-1,0,-1);'),
        ('    w.flow.close();','    w.forms.close(); assert(w.forms);\n    w.flow.close();')
    ):
        code=n.opening.replace(src,code,before,after)
    src.write_text(code)


def tape(work):
    raw=(validate_work(work)/'inputs.txt').read_text()
    rows=[list(map(int,line.split())) for line in raw.splitlines()][:305]
    check(len(rows)==305 and all(len(r)==31 and r[:3]==[176011,58550+i,i]
          for i,r in enumerate(rows,1)), 'recipient tape')
    check(rows[8][4]==84 and rows[7][4]==78 and rows[-1][3]==0,'focal choice')
    return [(r[3],r[4],r[11:18]) for r in rows]


def recover(work,mode):
    row=next(x for x in n.d5.assignments() if int(x['seed'])==m.FOCUS)
    prior=next(x for x in json.loads(n.d5.RESULT.read_bytes())['rows'] if x['seed']==m.FOCUS)
    archive=json.loads(m.first.native.old.SOURCE.read_bytes())
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        base=Path(tmp)/'archive'
        base.with_suffix('.stimuli').write_text(''.join(
            ' '.join(map(str,[action,val,*points]))+'\n' for action,val,points in tape(work)))
        exe=n.opening.build(Path(tmp),mode,n.a.HERE/'depth.cpp',customize=patch)
        flow,_=n.capture(exe,base,row,prior)
        check(sha256(flow).hexdigest()==archive['native_sha256'],'transmission drift')
        forms=base.with_suffix('.forms').read_bytes()
        (work/(mode+'.forms')).write_bytes(forms)
        (work/(mode+'.source')).write_text(n.a.source(exe)+'\n')
        return sha256(forms).hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    work=cli.parse_args().work.resolve()
    check(work.is_dir() and not work.is_relative_to(n.d5.REPO),'external workspace')
    validate_work(work)
    for mode in n.d5.MODES:
        for ext in ('.forms','.source'):
            target=work/(mode+ext)
            check(not target.exists() and not target.is_symlink(),'use fresh external output paths')
    with ThreadPoolExecutor(max_workers=1) as pool:
        out=list(pool.map(lambda mode:recover(work,mode),n.d5.MODES))
    check(len(set(out))==1,'different native observations')
    print(out[0])


if __name__=='__main__':
    main()
