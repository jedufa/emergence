"""Check the frozen study or compare two independently regenerated builds."""
import argparse
from hashlib import sha256
from pathlib import Path
import tempfile

if __package__:
    from . import run, direction, pulse, deletion, individual, natural
else:
    import run, direction, pulse, deletion, individual, natural

STUDIES={
    'function':(run,('results.csv','audit.csv')),
    'direction':(direction,('direction.csv','probe.csv')),
    'pulse':(pulse,('pulse.csv','flows.csv')),
    'deletion':(deletion,('deletion.csv',)),
    'individual':(individual,('individual.csv','background.csv','donor_groups.csv')),
    'natural':(natural,('natural.csv','retained.csv')),
}
DATA=run.HERE/'data'
HEADER=['study','build','raw_files','raw_manifest_sha256','table','table_sha256']
require=run.w.require


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def raw(path):
    # All emitted native snapshots, private state, stdout and stderr.
    names=sorted(p for p in path.iterdir() if p.name.startswith('frame') or
                 p.name in ('stdout.txt','stderr.txt'))
    records=''.join(f'{digest(p)}  {p.name}\n' for p in names)
    return len(names),sha256(records.encode()).hexdigest()


def compare(study,main,alt):
    module,names=STUDIES[study]
    receipts=[]
    paths=[main,alt]
    for mode,path in zip(('main','alt'),paths):
        count,summary=raw(path)
        # Re-read native bytes and controls instead of trusting the exported CSVs.
        with tempfile.TemporaryDirectory() as work:
            scratch=Path(work)
            if module in (individual,natural):
                (scratch/'frame.entry').write_bytes((path/'frame.entry').read_bytes())
            if module is natural:
                natural.compare_focal(path,DATA)
            module.export(scratch,*run.collect(path))
            for name in names:
                require((scratch/name).read_bytes()==(path/name).read_bytes(),
                        f'{study}/{mode} export mismatch: {name}')
                receipts.append([study,mode,count,summary,name,digest(path/name)])
    half=len(names)
    require([r[2:] for r in receipts[:half]]==[r[2:] for r in receipts[half:]],
            study+' CPU builds disagree')
    return receipts


def check(folder):
    run.verify_rows(run.table(folder/'results.csv'),run.table(folder/'audit.csv'))
    direction.verify(run.table(folder/'direction.csv'),run.table(folder/'probe.csv'),folder)
    pulse.verify(run.table(folder/'pulse.csv'),run.table(folder/'flows.csv'),folder)
    deletion.verify(run.table(folder/'deletion.csv'),folder)
    cases=run.table(folder/'individual.csv')
    individual.verify(cases,folder)
    donors=run.table(folder/'donor_groups.csv')
    require([int(r['donor']) for r in donors]==list(range(20)),'donor coverage')
    for donor in donors:
        for arm in individual.OPERATIONS:
            group=[r for r in cases if r['donor']==donor['donor'] and r['arm']==arm]
            require({r['id'] for r in group}=={donor['id']} and sum(int(r['parent_events'])
                    for r in group)==int(donor['parents_'+arm]),'parent count drift')
    background=run.table(folder/'background.csv')
    require([int(r['agents']) for r in background]==[512,162,14,137,20],'background drift')
    for key,col in [('unordered_pair','unordered_pairs'),('strand','tagged_strands'),
                    ('expressed_circuit','expressed_circuits')]:
        require(len({r[key] for r in donors})==int(background[-1][col]),'donor grouping')
    natural.verify(run.table(folder/'natural.csv'),run.table(folder/'retained.csv'),folder)
    rows=run.table(folder/'receipts.csv')
    expected=[(study,mode,name) for study,(_,names) in STUDIES.items()
              for mode in ('main','alt') for name in names]
    require([(r['study'],r['build'],r['table']) for r in rows]==expected,'receipt coverage')
    raw_receipts={}
    for r in rows:
        require(digest(folder/r['table'])==r['table_sha256'],'stored table was changed')
        pair=(int(r['raw_files']),r['raw_manifest_sha256'])
        require(pair[0]>0 and run.w.a.DIGEST.fullmatch(pair[1]) and
                pair==raw_receipts.setdefault(r['study'],pair),'receipt mismatch')
    print('Verified six studies, paired build receipts and all retained numerical controls.')


def replay(root):
    root.mkdir()
    receipts=[]
    # One CPU process at a time. Both compiler/mating variants must agree.
    for study,(module,names) in STUDIES.items():
        main,alt=(root/(study+'-'+mode) for mode in ('main','alt'))
        module.simulate(main,'main')
        module.simulate(alt,'alt')
        receipts+=compare(study,main,alt)
        for name in names:
            require((main/name).read_bytes()==(DATA/name).read_bytes(),study+' retained result drift')
    require(run.w.a.encode(HEADER,receipts)==(DATA/'receipts.csv').read_bytes(),
            'replayed raw digests differ')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',type=Path,help='new output directory for both CPU builds')
    a=p.parse_args()
    check(DATA)
    if a.replay:
        replay(a.replay)
        print('Reproduced both raw builds, all outcomes and every digest.')
