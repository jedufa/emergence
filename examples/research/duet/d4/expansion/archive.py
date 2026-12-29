"""Lossless public block tables. No binaries, raw individual records or private paths."""
import argparse
import json
from pathlib import Path
import tempfile

from .. import audit, campaign, describe, functional, paired, run as r
from . import alternating, causal, ledger

# Native launch, assessor and allocation pins remain separate. Only the
# reporting side changed between the two D4 snapshots.
WORLD = 'f743b8fd4d64bf557d2bc14b8637a678fca71c7b'
REVIEW = '81697c21fecc5910a04fa75feb3cd1063d7cdfb8'
GROUPS = {f'g{i//4+1}':campaign.BLOCKS[i:i+4] for i in range(0,16,4)}
TABLES = {'worlds':('results.csv','circuits.csv'),
          'interventions':tuple(k+'/'+name for k in causal.FLAGS for name in causal.FILES),
          'readings':('readings/functional.csv','readings/endpoints.csv')}
DOCS = {'worlds':('receipt.json','model.json','paired.json'),
        'interventions':tuple(k+'/'+name for k in causal.FLAGS for name in ('receipt.json','audit.json')),
        'readings':('readings/receipt.json','readings/audit.json')}


def members(group,kind):
    r.require(group in GROUPS and kind in TABLES and (kind!='readings' or group=='g1'),'unknown group')
    return GROUPS[group]


def package(src, folder, group, kind):
    r.require(not folder.is_relative_to(r.REPO),'external directory required')
    blocks = members(group,kind)
    if kind=='worlds':
        r.require(not any((src/b/'replay-request.json').exists() for b in blocks),
                  'only the original plans belong in the expansion archive')
    folder.mkdir(parents=True)
    metadata = dict(group=group,kind=kind,launch=WORLD,assessment=REVIEW,tables={},blocks={})
    for b in blocks:
        metadata['blocks'][b] = {k:r.assist.load(src/b/k) for k in DOCS[kind]}
    for path in TABLES[kind]:
        sections,head,body = {},None,[]
        for b in blocks:
            file = src/b/path
            if kind=='interventions' and not file.exists():
                r.require(not metadata['blocks'][b][path.split('/')[0]+'/receipt.json']['selected'],
                          'missing nonempty table')
                continue
            raw = file.read_bytes()
            lines = raw.splitlines(keepends=True)
            head = head or lines[0]
            r.require(lines[0]==head and raw.endswith(b'\n'), 'schema or line break')
            sections[b]=dict(rows=len(lines)-1,sha256=r.digest(file))
            body.extend(lines[1:])
        if sections:
            name = path.replace('/','-')
            (folder/name).write_bytes(head+b''.join(body))
            metadata['tables'][path]=sections
    r.emit(folder/'index.json',metadata)


def unpack(folder, root, group, kind):
    r.require(not root.is_relative_to(r.REPO), 'external directory required')
    blocks = members(group,kind)
    info = r.assist.load(folder/'index.json')
    r.require([info[k] for k in ('group','kind','launch','assessment')]==[group,kind,WORLD,REVIEW]
              and set(info['blocks'])==set(blocks) and set(info['tables'])<=set(TABLES[kind]),
              'archive identity')
    for b in blocks:
        data = info['blocks'][b]
        r.require(set(data)==set(DOCS[kind]), 'document inventory')
        for k in DOCS[kind]:
            file = root/b/k
            file.parent.mkdir(parents=True,exist_ok=True)
            if k=='receipt.json':
                with file.open('xb') as f:
                    f.write(r.assist.encode(data[k]))
            else:
                r.emit(file,data[k])
    for path in TABLES[kind]:
        sections = info['tables'].get(path,{})
        expected = [b for b in blocks if kind!='interventions' or
                    info['blocks'][b][path.split('/')[0]+'/receipt.json']['selected']]
        r.require(list(sections)==expected, 'table inventory')
        if not expected:
            continue
        lines = (folder/path.replace('/','-')).read_bytes().splitlines(keepends=True)
        pos = 1
        for b,part in sections.items():
            n = part['rows']
            r.require(type(n) is int and n>=0 and pos+n<=len(lines), 'table length')
            file = root/b/path
            with file.open('xb') as f:
                f.write(lines[0])
                f.writelines(lines[pos:pos+n])
            r.require(r.digest(file)==part['sha256'], 'reconstituted table')
            pos+=n
        r.require(pos==len(lines), 'extra rows')


def check(root, blocks, kind):
    for b in blocks:
        if kind=='worlds':
            ledger.check(root/b,b)
        elif kind=='interventions':
            for key in causal.FLAGS:
                path = root/b/key
                value = causal.verify(root,b,key,path)
                r.require(value==r.assist.load(path/'audit.json'), 'mechanism summary')
        else:
            path = root/b/'readings'
            value = functional.check(root/b,b,path,aggregates=True)
            r.require(value==r.assist.load(path/'audit.json'),'functional summary')


def describe_blocks(root, blocks, mechanisms=False):
    a,b=paired.ARMS
    r.require(tuple(blocks)==campaign.BLOCKS[:len(blocks)],'ordered block prefix required')
    rows = [x for block in blocks for x in audit.rows(root/block/'results.csv')]
    counts = [x for block in blocks for x in audit.rows(root/block/'circuits.csv')]
    groups = {k:[describe.decode(x) for x in rows if x['arm']==k] for k in (a,b)}
    def endpoint(k):
        return {x['seed']:int(bool(x['active'])) for x in groups[k]}
    r.require(len(endpoint(a))==len(endpoint(b))==len(blocks)*128 and
              endpoint(a).keys()==endpoint(b).keys(),'founder coverage')
    out = dict(blocks=list(blocks),origins=len(endpoint(a)),worlds=len(rows),
               ticks=sum(int(x['ticks']) for x in rows),decisions=sum(int(x['decisions']) for x in rows),
               contrast=r.assist.contrast(endpoint(b),endpoint(a),1,False),arms={})
    for k,data in groups.items():
        info = describe.summarize(data)
        info.update(births=sum(x['births'] for x in data),
                    returns=sum(x['returns'] for x in data),
                    revisits=sum(x['revisits'] for x in data),
                    relocated=sum(x['relocated'] for x in data))
        info['carriers']={}
        for phase in ('entry','normal'):
            roster = [x for x in counts if x['arm']==k and x['phase']==phase]
            info['carriers'][phase]={key:audit.bits(roster,key) for key in
                                      ('narrow','wide','beyond','multiple')}
        out['arms'][k] = info
    if mechanisms:
        result = {}
        for label in causal.FLAGS:
            cases = [r.assist.load(root/block/label/'audit.json') for block in blocks]
            hits = [s for q in cases for s in q['hits']]
            controls = [x for block,case in zip(blocks,cases) if case['analyzed']
                        for x in audit.rows(root/block/label/'cases.csv') if x['trial']=='unrelated']
            n = sum(q['assigned'] for q in cases)
            m = sum(q['entrants'] for q in cases)
            result[label] = dict(hits=hits,assigned=n,entrants=m,
                carriers=sum(len(q['carriers']) for q in cases),
                placements=alternating.combine([q['placements'] for q in cases]),
                control=dict(copies=len(controls),available=audit.bits(controls,'available'),
                             changed=audit.bits(controls,'altered'),
                             eligible_decisions=sum(int(x['available']) for x in controls)),
                loss=[x for q in cases for x in q['loss']],rescue=[x for q in cases for x in q['rescue']],
                all_interval=describe.interval(len(hits),n),
                entry_interval=describe.interval(len(hits),m) if m else None)
        out['mechanisms']=result
        out['additional'] = sorted(set(result['wide']['hits'])-set(result['narrow']['hits']))
    return out


def materialize(path, root):
    """Recreate identical per-block ledgers for later assays without re-running evolution."""
    r.require(not root.resolve().is_relative_to(r.REPO) and not any(root.iterdir()),
              'empty external directory required')
    available={k:[] for k in TABLES}
    for kind in TABLES:
        for group in GROUPS:
            src = path/group/kind
            if not src.exists():
                continue
            unpack(src,root,group,kind)
            batch = members(group,kind)
            check(root,batch,kind)
            available[kind].extend(batch)
    w,m = available['worlds'],available['interventions']
    r.require(w and w[:len(m)]==m,'missing or unordered worlds')
    data = describe_blocks(root,w,m==w)
    if m and m!=w:
        data['interim_mechanisms'] = describe_blocks(root,m,True)['mechanisms']
    if available['readings']:
        data['readings'] = alternating.combine(
            [r.assist.load(root/b/'readings/audit.json') for b in available['readings']])
    return data


def verify_release(path):
    with tempfile.TemporaryDirectory() as name:
        return materialize(path, Path(name))


def evidence(full=False):
    """An offline Assist view of the shipped expansion. Never starts a world."""
    path=r.HERE/'data/expansion'
    report=verify_release(path)
    done=len(report['blocks'])==len(campaign.BLOCKS) and 'mechanisms' in report
    if (path/'audit.json').exists():
        r.require(done and report==r.assist.load(path/'audit.json'),'release summary drift')
    out=dict(ok=True,study='d4-expansion',complete=done,
             origins=report['origins'],worlds=report['worlds'],blocks=len(report['blocks']),
             rotating_minus_static=report['contrast'],
             arms={k:{j:v[j] for j in ('at2400','at4800','entry','survived')}
                   for k,v in report['arms'].items()},
             scope='Paired population endpoints. Geometry and timing change together.')
    if 'mechanisms' in report:
        out['interventions']={k:dict(entry_carriers=v['carriers'],strict_hits=v['hits'])
                              for k,v in report['mechanisms'].items()}
    if full:
        out['detail']=report
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='operation',required=True)
    pack = cmd.add_parser('pack')
    pack.add_argument('source',type=Path)
    pack.add_argument('folder',type=Path)
    pack.add_argument('group',choices=GROUPS)
    pack.add_argument('kind',choices=TABLES)
    restore = cmd.add_parser('restore')
    restore.add_argument('folder',type=Path)
    restore.add_argument('destination',type=Path)
    verify = cmd.add_parser('verify')
    verify.add_argument('folder',type=Path)
    a=cli.parse_args()
    if a.operation=='pack':
        package(a.source.resolve(),a.folder.resolve(),a.group,a.kind)
    else:
        folder=a.folder.resolve()
        if a.operation=='restore':
            root=a.destination.resolve()
            r.require(not root.is_relative_to(r.REPO),'external directory required')
            root.mkdir(parents=True)
            result=materialize(folder,root)
        else:
            result=verify_release(folder)
        print(json.dumps(result,sort_keys=True,indent=2))
