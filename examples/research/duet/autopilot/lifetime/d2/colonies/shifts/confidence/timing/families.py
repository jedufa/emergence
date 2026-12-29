"""Marked family futures at a saved endpoint. No behavioral selection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile
from .generate import BASE, HERE, add_clock, edit, family as f, timed, METRICS

START = (53000000, 54000000)
HALF = 4096
FIELDS = [*f.FIELDS, 'gate', 'visits', 'founder_visits', 'gains', 'losses', 'wait', 'net']


def driver(alt=False, flat=False, transmission=False, diagonal=False):
    base, body = add_clock(f.driver(alt)).split('void future(')
    body = 'void future(' + timed(body)
    body = edit(body, 'int id, bool reset,', 'int id, int gate, bool reset,')
    body = edit(body, 'Family family;', 'Family family; '+METRICS+'''
    int visits=0, founder_visits=0, gains=0, losses=0, wait=0, net_total=0;
    pop[slot].founder=true;''')
    base = edit(base, 'tag=false;', 'tag=false, founder=false;')
    body = edit(body,'x.energy+=net;', '''if(x.tag) {
                    if(u==strong && !cue && !grab) {
                        ++visits;
                        founder_visits+=x.founder;
                    }
                    gains+=net>0;
                    losses+=net==-10;
                    wait+=!grab;
                    net_total+=net;
                }
                x.energy+=net;''')
    # One row per variant. A visit describes the address of the edit,
    # including after a descendant mutation. Founder never mutates.
    if not flat:
        base = edit(base,"<<changes<<'\\n';",
                    "<<changes;")
        body = edit(body,'family.write(out,id,reset,tick);',"""family.write(out,id,reset,tick);
    assert(gains+losses+wait==family.steps && 9*gains-10*losses-wait==net_total);
    assert(firsts+direct+delayed==a.choices-a.gaps);
    assert(!(gate?early:late));
    out<<' '<<gate<<' '<<visits<<' '<<founder_visits<<' '<<gains<<' '<<losses
       <<' '<<wait<<' '<<net_total<<'\\n';""")
    gates = '2' if flat else '0,1'
    body = edit(body, 'for(bool reset:', 'for(int gate:{'+gates+'}) for(bool reset:')
    if transmission:
        # Keep the actual resident, copy a specified destination to
        # immediate offspring, then apply the usual mutation proposal.
        target = 'reset' if diagonal else '!reset'
        body = edit(body, 'auto g=x.g;', """auto g=x.g;
                if(x.founder) g.code[site]=("""+target+""")?0:strong;
                auto inherited=g;""")
        body = edit(body, 'x.tag && x.g.code!=g.code;', 'x.tag && inherited.code!=g.code;')
    return base+edit(body,'future(id,reset,slot','future(id,gate,reset,slot')


def run(folder, j, block, cross=False, flat=False, transmission=False, diagonal=False):
    pool = f.POOLS[j]
    alt = bool(block) ^ cross
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'families.cpp'
        path.write_text(driver(alt,flat,transmission,diagonal))
        exe = BASE.build(path.parent,alt,path)
        count = 16 if flat or diagonal else HALF
        first = f.START+j*f.COUNT if flat else START[j]+block*HALF
        args = [pool, first, count, *f.selection(pool)]
        data = subprocess.check_output([exe,*map(str,args)], cwd=work)
        f.check(data == f.reference(pool), 'endpoint mismatch')
        for name,fields in [('population',f.SLOTS),('futures',f.FIELDS if flat else FIELDS)]:
            data = (path.parent/(name+'.txt')).read_bytes().decode('ascii').replace(' ',',')
            if flat or name=='population':
                old = (f.HERE/(name+'.csv')).read_text().splitlines(keepends=True)
                first = 1+j*(256 if name=='population' else 2*f.COUNT)
                f.check(data==''.join(old[first:first+len(data.splitlines())]), name+' replay')
            if name=='futures' and not flat:
                f.check(len(data.splitlines())==4*count,'missing rows')
                target=folder/f'{pool}-{block}.csv'
                with target.open('x') as out:
                    out.write(','.join(fields)+'\n'+data)
                print(target.name,sha256(target.read_bytes()).hexdigest(),flush=True)


def main(folder, cross=False, jobs=2, flat=False, transmission=False, diagonal=False):
    if (flat and transmission) or (diagonal and not transmission):
        raise ValueError("invalid intervention")
    if jobs not in range(1,5):
        raise ValueError('workers')
    folder.mkdir()
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        futures=[ex.submit(run,folder,j,b,cross,flat,transmission,diagonal) for b in (0,1) for j in (0,1)]
        for fut in futures:
            fut.result()


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--cross',action='store_true')
    p.add_argument('--flat',action='store_true')
    p.add_argument('--transmission',action='store_true')
    p.add_argument('--diagonal',action='store_true')
    main(**vars(p.parse_args()))
