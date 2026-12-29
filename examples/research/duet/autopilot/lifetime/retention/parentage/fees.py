"""Measure parentage charges and controller upkeep in the factual archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from . import measure as m

n,check=m.n,m.check


def patch(cu, header, directory, alternate):
    n.customize(cu,header,directory,alternate)
    src=directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    code=src.read_text()
    for before,after in (
        ('    Levels member','    std::ofstream payments;\n    Levels member'),
        ('        flow.open(base+".flow");','        flow.open(base+".flow"); payments.open(base+".pay");'),
        ('        if (frozen) transmit(z,j,a,b,bits);','''        if (frozen) {
            transmit(z,j,a,b,bits);
            for (int p:{a,b}) {
                int final=field<std::int16_t>(z.w.row,kEnergyOffset)[p];
                int initial=gate::before[p],due=gate::fee[p];
                assert(gate::action[p]==0 && gate::amount[p]==0 && (due==0 || due==1));
                assert(initial-due==gate::ready[p] && initial-due-15==final && final>=45);
                payments<<step<<' '<<member[p].uid<<' '<<e.agent_id<<' '
                        <<initial<<' '<<due<<' '<<final<<'\\n';
            }
        }'''),
        ('    w.flow.close();','    w.payments.close(); assert(w.payments);\n    w.flow.close();')
    ):
        code=n.opening.replace(src,code,before,after)
    src.write_text(code)


def capture(work,mode):
    row=next(x for x in n.d5.assignments() if int(x['seed'])==m.FOCUS)
    prior=next(x for x in json.loads(n.d5.RESULT.read_bytes())['rows'] if x['seed']==m.FOCUS)
    archive=json.loads(m.first.native.old.SOURCE.read_bytes())
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        base=Path(tmp)/'archive'
        exe=n.opening.build(Path(tmp),mode,n.a.HERE/'depth.cpp',customize=patch)
        flow,_=n.capture(exe,base,row,prior)
        check(sha256(flow).hexdigest()==archive['native_sha256'],'transmission drift')
        raw=base.with_suffix('.pay').read_bytes()
        check(len(raw.splitlines())==2*len(archive['donors']),'both parents')
        (work/(mode+'.fees')).write_bytes(raw)
        (work/(mode+'.fee_source')).write_text(n.a.source(exe)+'\n')
        return sha256(raw).hexdigest()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    work=cli.parse_args().work.resolve()
    check(work.is_dir() and not work.is_relative_to(n.d5.REPO),'external directory')
    with ThreadPoolExecutor(max_workers=2) as pool:
        out=list(pool.map(lambda mode:capture(work,mode),n.d5.MODES))
    check(len(set(out))==1,'payment build drift')
    print(out[0])
