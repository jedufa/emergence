"""Observe only the original tape of 176011 and the settlement of its target tick."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from ...activation import native as observer

n, check, digest = observer.n, observer.check, observer.digest
r = observer.r
HERE = Path(__file__).resolve().parent
UID, TICK, CHOICE, EDIT = 176011, 58855, 305, 9


def patch(cu, header, directory, alternate):
    observer.patch(cu,header,directory,alternate)
    edit = n.opening.replace
    src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    code = src.read_text()
    for before, after in (
        ('        start_observing(base);',
         '        start_observing(base);\n        parent_176011_log.open(base+".family");\n        sensor_176011_log.open(base+".sensors");'),
        ('        note_choice(z,tick);', r"""        note_choice(z,tick);
        if (tick+1==58855) {
            for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
                parent_176011_log<<"E "<<j<<' '<<z.w.ids()[j]<<' '<<z.w.positions()[j]<<' '
                      <<field<std::int16_t>(z.w.row,kEnergyOffset)[j]<<'\n';
            }
        }"""),
        ('    w.stop_observing();',
         '    w.stop_observing();\n    parent_176011_log.close(); assert(parent_176011_log);\n    sensor_176011_log.close(); assert(sensor_176011_log);')
    ):
        code = edit(src,code,before,after)
    src.write_text(code)
    code = cu.read_text()
    before = 'bool collect_scores=false;'
    code = edit(cu,code,before,'std::ofstream parent_176011_log,sensor_176011_log;\n'+before)
    before = '    int ties = 0;\n    int selected = 0;'
    code = edit(cu,code,before,(HERE/'sensors.hpp').read_text()+before)
    before = '    gate::meter(slot, next_energy, action,'
    code = edit(cu,code,before,r"""    if (tick+1==58855 && ids[slot]==176011) {
        assert(action==0 && !science_world_control && spoiled);
        parent_176011_log<<"F "<<tick+1<<' '<<slot<<' '<<site<<' '<<energy[slot]<<' '<<next_energy
              <<' '<<resource[site]<<' '<<traits[expressed_trait_index(2,slot)]<<' '
              <<int(spoiled[site])<<' '<<next_health<<' '<<age[slot]<<' '
              <<traits[expressed_trait_index(6,slot)]<<'\n';
    }
""" + before)
    before = '    gate::observe(row, tick, action_get, site_winner_slots, minimum_energy);'
    code = edit(cu,code,before,before+r"""
    if (tick+1==58855) {
        const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
        parent_176011_log<<"H "<<tick+1<<' '<<kWorldWidth<<' '<<kCapacity<<' '<<minimum_energy
              <<' '<<header[kNextAgentId]<<'\n';
        for (int j=0;j<kCapacity;++j) if (is_alive(alive,j)) {
            assert(occupancy[position[j]]==j);
            const auto mate=site_winner_slots[j];
            parent_176011_log<<"P "<<j<<' '<<ids[j]<<' '<<position[j]<<' '<<action_get(j)<<' '
                  <<energy[j]<<' '<<traits[expressed_trait_index(0,j)]<<' '
                  <<(mate==kEmpty?0:ids[mate])<<'\n';
        }
    }""")
    cu.write_text(code)


def private_work(work,empty=False):
    work = Path(work).resolve(strict=True)
    check(work.is_dir() and not work.is_relative_to(n.d5.REPO.resolve()),
          'use a private temporary directory outside the repository')
    status = work.stat()
    check(status.st_uid==os.getuid() and not (status.st_mode & 0o077),
          'private directory required')
    if empty:
        check(not any(work.iterdir()), 'empty destination required')
    return work


def _observe(tmp, mode, archive):
    tmp = private_work(tmp,empty=True)
    ref = json.loads(n.d5.RESULT.read_bytes())
    check(digest(n.d5.PANEL.read_bytes())==ref['panel_sha256'], 'panel')
    row = next(x for x in n.d5.assignments() if int(x['seed'])==r.source.SEED)
    prior = next(x for x in ref['rows'] if x['seed']==r.source.SEED)
    original = json.loads((r.source.DATA/'summary.json').read_bytes())
    path = tmp/'archive'
    path.with_suffix('.wanted').write_text(''.join(f'{i}\n' for i in sorted(archive['last'])))
    path.with_suffix('.observe').write_text(f'{UID}\n')
    exe = n.opening.build(tmp,mode,n.a.HERE/'depth.cpp',customize=patch)
    flow,_ = n.capture(exe,path,row,prior)
    check(digest(flow)==archive['native_sha256'], 'transmission')
    for key,target in (('choices',original['choices']),('matches',original['hashes']['matches.txt'])):
        check(digest(path.with_suffix('.'+key).read_bytes())==target, 'endpoint drift '+key)
    raw = path.with_suffix('.active').read_bytes()
    family = path.with_suffix('.family').read_bytes()
    parents = path.with_suffix('.parents').read_bytes()
    relevant = [(t,slot,i,p,q) for t,slot,i,p,q in n.PARENTS.iter_unpack(parents)
                if i==UID or t==TICK]
    check(relevant[0][0]==TICK-CHOICE and relevant[0][2]==UID, 'birth clock')
    for t,slot,i,p,q in relevant:
        check((p,q)==tuple(x//2 for x in archive['donors'][i-archive['first_child']]), 'lineage')
    check(len(raw.splitlines())>=CHOICE and family, 'capture')
    keep = {'inputs.txt':b''.join(raw.splitlines(keepends=True)[:CHOICE]),
            'sensors.txt':path.with_suffix('.sensors').read_bytes(),
            'family.txt':family,'births.txt':''.join(' '.join(map(str,x))+'\n' for x in relevant).encode()}
    print(mode, 'all historical frame, lineage and choice hashes matched',flush=True)
    return n.a.source(exe), keep, digest(raw)


def capture(work):
    work = private_work(work,empty=True)
    archive = json.loads(r.source.SOURCE.read_bytes())
    sources, first = {}, None
    for mode in n.d5.MODES:
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            stamp, records, full = _observe(Path(tmp),mode,archive)
        sources[mode] = stamp
        if not first:
            first = (records,full)
        check(first==(records,full), 'build drift')
    check(len(set(sources.values()))==2, 'independent sources')
    meta = dict(sources=sources, full=full, archive=digest(r.source.SOURCE.read_bytes()),
                records={k:digest(v) for k,v in records.items()}, plan=digest((HERE/'PLAN.md').read_bytes()))
    records['native.json'] = (json.dumps(meta,sort_keys=True,indent=2)+'\n').encode()
    for name,value in records.items():
        with (work/name).open('xb') as stream:
            os.fchmod(stream.fileno(),0o600)
            stream.write(value)
    return work


def validate_work(work):
    work = private_work(work)
    expected = json.loads((HERE/'summary.json').read_bytes())['evidence_sha256']
    path = work/'native.json'
    check(not path.is_symlink() and digest(path.read_bytes())==expected, 'observer evidence drift')
    meta = json.loads(path.read_bytes())
    check(meta['archive']==digest(r.source.SOURCE.read_bytes()) and
          meta['plan']==digest((HERE/'PLAN.md').read_bytes()),'source or plan drift')
    check(set(meta['sources'])=={'main','alt'} and len(set(meta['sources'].values()))==2,
          'independent sources')
    check(set(meta['records'])=={'inputs.txt','births.txt','family.txt','sensors.txt'}, 'record set')
    for name,expected in meta['records'].items():
        path = work/name
        check(not path.is_symlink() and digest(path.read_bytes())==expected,'record drift')
    return work


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True,help='empty private temporary directory outside the checkout')
    args = cli.parse_args()
    validate_work(capture(args.work))
    print('Both historical recordings agree')
