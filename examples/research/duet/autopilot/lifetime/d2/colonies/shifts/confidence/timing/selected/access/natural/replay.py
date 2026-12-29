"""Post hoc natural history of two exact tables. Run from the repository root."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path.cwd()))
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing import generate as g
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing.exposure import ref
from examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing.selected.generate import CODE, POOL

HERE = Path(__file__).resolve().parent
ALT = CODE[:30] + '5' + CODE[31:]
NAMES = ('other', 'source', 'neighbor')
FIELDS = 'birth tick parent_slot parent_birth parent child proposed_bit changed'.split()


def check(ok, text):
    if not ok:
        raise ValueError(text)


WATCH = r"""
    int identity[N], tracked[N]={};
    for(int j=0;j<N;++j) identity[j]=-1-j;
    auto which=[](const Genome& genome) {
        const auto text=genome.text();
        if(text=="SOURCE_TABLE") return 1;
        if(text=="OTHER_TABLE") return 2;
        return 0;
    };
    auto equivalent=[](const Genome& t, const char* reference) {
        bool seen[64]={true};
        int pending[64]={0}, end=1;
        for(int j=0;j<end;++j) {
            const int a=pending[j]/8, b=pending[j]%8;
            const int mask=t.code[a];
            if(mask!=reference[b]-'0') return false;
            for(int k=0;k<3;++k) {
                const int gain=k!=1 && (mask&(1<<k));
                for(int v=0;v<=gain;++v) {
                    const int next=8*t.code[8+6*a+2*k+v]+reference[8+6*b+2*k+v]-'0';
                    if(!seen[next]) { seen[next]=true; pending[end++]=next; }
                }
            }
        }
        return true;
    };
    auto group=[&](const Genome& t) {
        if(equivalent(t,"SOURCE_TABLE")) return 1;
        if(equivalent(t,"OTHER_TABLE")) return 2;
        return 0;
    };
    int totals[3][3]={}, first[3][3]={}, last[3][3]={};
    auto census=[&](int tick) {
        if(gate!=1) return;
        int n[3]={};
        int q[3]={};
        for(int j=0;j<N;++j) if(pop[j].energy>0) {
            ++n[which(pop[j].g)];
            ++q[group(pop[j].g)];
            if(tick==262144 && tracked[j])
                std::cerr<<"f "<<identity[j]<<' '<<tick<<" censored "<<pop[j].energy<<'\n';
        }
        std::cerr<<"p "<<tick<<' '<<q[0]<<' '<<q[1]<<' '<<q[2]<<'\n';
        if(tick==262144) {
            for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
                std::cerr<<"s "<<i<<' '<<j<<' '<<totals[i][j]<<' '<<first[i][j]
                         <<' '<<last[i][j]<<'\n';
            }
        }
        std::cerr<<"c "<<tick<<' '<<n[0]<<' '<<n[1]<<' '<<n[2]<<'\n';
    };
    census(0);
"""
BIRTH = r"""
                if(gate==1) {
                    const int source=which(x.g), target=which(g);
                    const int u=group(x.g), v=group(g);
                    if(!totals[u][v]++) first[u][v]=tick+1;
                    last[u][v]=tick+1;
                    if(u || v) {
                        if(u!=v) assert(changed);
                        std::cerr<<"t "<<a.born<<' '<<tick+1<<' '<<j<<' '<<identity[j]
                                 <<' '<<u<<' '<<v<<' '<<proposed<<' '<<x.g.text()
                                 <<' '<<g.text()<<'\n';
                    }
                    if(source || target) {
                        std::cerr<<"b "<<a.born<<' '<<tick+1<<' '<<j<<' '<<identity[j]
                                 <<' '<<source<<' '<<target<<' '<<proposed<<' '<<changed<<'\n';
                    }
                }
"""


def driver(alternate):
    start, body = g.driver(alternate).split('void branch(')
    watch = WATCH.replace('SOURCE_TABLE', CODE).replace('OTHER_TABLE', ALT)
    for old, new in [
        ('    auto initial=stored(pop);', watch+'    auto initial=stored(pop);'),
        ('                a.takes+=grab;', r'''                if(tracked[j]==2) {
                    std::cerr<<"o "<<identity[j]<<' '<<tick+1<<' '<<j<<' '<<x.energy
                             <<' '<<u<<' '<<cue<<' '<<paid<<' '<<grab<<' '<<net<<' '<<dst<<'\n';
                }
                a.takes+=grab;'''),
        ('                auto g=x.g;', '                auto g=x.g; int proposed=-1; bool changed=false;'),
        ('a.edits+=g.flip(mut(168));', 'proposed=mut(168); changed=g.flip(proposed); a.edits+=changed;'),
        ('                kids.push_back(', BIRTH+'                kids.push_back('),
        ('            for(const auto& child:kids) {',
         '            int birth=a.born-int(kids.size());\n            for(const auto& child:kids) {'),
        ('                    ++a.died;', r'''                    if(tracked[j]) {
                        std::cerr<<"f "<<identity[j]<<' '<<tick+1<<" depleted "<<x.energy<<'\n';
                        tracked[j]=0;
                    }
                    ++a.died;'''),
        ('                pop[slot]=child;', r'''                if(tracked[slot]) {
                    std::cerr<<"f "<<identity[slot]<<' '<<tick+1<<" displaced "<<pop[slot].energy<<'\n';
                }
                tracked[slot]=gate==1 ? group(child.g) : 0;
                identity[slot]=++birth;
                if(tracked[slot]) std::cerr<<"p0 "<<birth<<' '<<slot<<' '<<child.sign<<' '<<child.rule<<'\n';
                pop[slot]=child;'''),
        ('        auto finish=stored(pop);', '        census(cut); auto finish=stored(pop);')]:
        body = g.edit(body, old, new)
    return start+'void branch('+body


def replay(alternate, reference):
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)/'watch.cpp'
        source.write_text(driver(alternate))
        exe = g.BASE.build(source.parent, alternate, source)
        run = subprocess.run([exe, str(POOL), str(POOL+1)], capture_output=True, check=True)
    check(run.stdout == reference, 'nine-line historical ledger mismatch')
    return run.stderr


def equivalent(code, target):
    """Equality over the closure of paired rows under physical observations."""
    x, y = tuple(map(int, code)), tuple(map(int, target))
    pending, visited = [(0, 0)], set()
    while pending:
        i, j = pending.pop()
        if (i, j) in visited:
            continue
        visited.add((i, j))
        if x[i] != y[j]:
            return False
        for k in (0, 1, 2):
            left, right = 8+6*i+2*k, 8+6*j+2*k
            pending.append((x[left], y[right]))
            if k != 1 and x[i] & (1 << k):
                pending.append((x[left+1], y[right+1]))
    return True


def flip(code, bit):
    return format(int(code[::-1], 8) ^ (1 << bit), '056o')[::-1]


def report():
    check(POOL == 13000136 and CODE[30] == '4' and int(ALT[::-1], 8)^int(CODE[::-1], 8) == 1 << 90,
          'genotype mismatch')
    raw, births = ref(g.HERE/'first', POOL)
    observed = replay(False, raw)
    check(observed == replay(True, raw), 'birth monitor mismatch')
    last = raw.decode('ascii').splitlines()[-1].split()
    check(last[:5] == ['b', str(POOL), '1', '1', '262144'] and last[25] == CODE, 'endpoint draw')
    hist = dict((k, int(v)) for k, v in (x.split(',') for x in last[31:]))
    check(not equivalent(CODE, ALT), 'distinct behavior')
    checkpoints, classes, flows = {}, {}, {}
    transitions_log = io.StringIO()
    tw = csv.writer(transitions_log, lineterminator='\n')
    tw.writerow(['birth', 'tick', 'parent_slot', 'parent_birth', 'from', 'to',
                 'bit', 'parent_code', 'child_code'])
    sites = {1: Counter(), 2: Counter()}
    functional_births, fates, parent_counts, functional_codes = {}, {}, Counter(), set()
    starts, children, trace = {}, {}, io.StringIO()
    ow = csv.writer(trace, lineterminator='\n')
    ow.writerow('birth tick slot energy state cue payment took net destination'.split())
    progress, triggers = {}, Counter()
    prior_table, prior_state, differing_writes = {}, {}, Counter()
    records = {}
    output = io.StringIO()
    writer = csv.writer(output, lineterminator='\n')
    writer.writerow(FIELDS)
    counts, first, final = Counter(), {}, {}
    for line in observed.decode('ascii').splitlines():
        kind, *items = line.split()
        if kind == 'p0':
            birth, slot, sign, rule = map(int, items)
            check(birth not in starts, 'reused placement')
            starts[birth] = (slot, sign, rule)
            continue
        if kind == 'o':
            birth, tick, slot, e, z, cue, paid, took, net, dst = map(int, items)
            start, group = functional_births[birth]
            check(group == 2 and starts[birth][0] == slot, 'neighbor census')
            check(progress.get(birth, (start+1, 64, 0)) == (tick, e, z), 'trajectory')
            x = tuple(map(int, children[birth]))
            k = cue+1
            check(took == ((x[z] >> k) & 1) and net == ((9 if cue == paid else -10) if took else -1)
                  and dst == x[8+6*z+2*k+(net > 0)], 'trajectory score')
            triggers[birth] += z == 4 and k == 2 and net <= 0
            # Revert the observed birth mutation on a separate reader of
            # the recorded tape. Both readers start with the newborn state.
            previous = prior_state.get(birth, 0)
            old = prior_table[birth]
            check(((old[previous] >> k) & 1) == took, 'parent action differs on this tape')
            prior_state[birth] = old[8+6*previous+2*k+(net > 0)]
            differing_writes[birth] += dst != prior_state[birth]
            next_energy = e+net
            progress[birth] = (tick+1, next_energy-64*(next_energy >= 128), dst)
            ow.writerow(items)
            continue
        if kind == 'p':
            tick, *values = map(int, items)
            classes[tick] = dict(zip(NAMES, values, strict=True))
            continue
        if kind == 's':
            x, y, count, start, end = map(int, items)
            flows[NAMES[x]+'_to_'+NAMES[y]] = dict(count=count, first=start or None, last=end or None)
            continue
        if kind == 'f':
            birth, tick, reason, energy = items
            check(int(birth) not in fates, 'duplicate terminal state')
            fates[int(birth)] = (int(tick), reason, int(energy))
            continue
        if kind == 't':
            birth, tick, slot, parent, x, y, bit = map(int, items[:-2])
            old, new = items[-2:]
            def classify(code):
                return 1 if equivalent(code, CODE) else 2 if equivalent(code, ALT) else 0
            check(classify(old) == x and classify(new) == y, 'functional transition')
            if old != new:
                check(bit >= 0 and flip(old, bit) == new, 'mutational edge')
            if x and y and x != y:
                sites[x][bit] += 1
            if y:
                check(birth not in functional_births, 'reused birth ID')
                functional_births[birth] = (tick, y)
                children[birth] = new
                if y == 2:
                    prior_table[birth] = tuple(map(int, old))
            if x == 1:
                parent_counts[old] += 1
            if y == 1:
                functional_codes.add(new)
            tw.writerow([birth, tick, slot, parent, NAMES[x], NAMES[y], bit, old, new])
            continue
        if kind == 'c':
            tick, *values = map(int, items)
            checkpoints[tick] = dict(zip(NAMES, values, strict=True))
            continue
        check(kind == 'b', 'record type')
        birth, tick, slot, parent, x, y, proposed, changed = map(int, items)
        check(0 < birth <= births[1] and birth not in records and 0 <= slot < 256 and
              0 < tick <= 262144 and parent < birth and -1 <= proposed < 168,
              'birth identity')
        if parent > 0 and x:
            check(records[parent][0] == x and records[parent][1] < tick, 'source parent')
        check(bool(x or y) and changed == int(x != y), 'mutation status')
        if x and y and x != y:
            check(proposed == 90, 'direct substitution')
        if changed:
            check(proposed >= 0, 'missing mutation proposal')
        records[birth] = (y, tick)
        key = NAMES[x]+'_to_'+NAMES[y]
        counts[key] += 1
        first.setdefault(key, tick)
        final[key] = tick
        writer.writerow([birth, tick, slot, parent, NAMES[x], NAMES[y], proposed, changed])
    check(list(checkpoints) == [0, 16384, 65536, 262144], 'census horizons')
    end = checkpoints[262144]
    check(sum(end.values()) == sum(hist.values()) and end['source'] == hist.get(CODE, 0)
          and end['neighbor'] == hist.get(ALT, 0), 'final census mismatch')
    transitions = {}
    for a in NAMES:
        for b in NAMES:
            if a == b == 'other':
                continue
            key = a+'_to_'+b
            transitions[key] = dict(count=counts[key], first=first.get(key), last=final.get(key))
    check(sum(v['count'] for v in flows.values()) == births[1] and len(flows) == 9, 'all classes')
    check(list(classes) == list(checkpoints), 'functional census')
    for tick in classes:
        check(sum(classes[tick].values()) == sum(checkpoints[tick].values()), 'living census')
    for i, pattern in [(1, CODE), (2, ALT)]:
        check(sum(n for t, n in hist.items() if equivalent(t, pattern)) ==
              classes[262144][NAMES[i]], 'functional endpoint')
        check(sum(sites[i].values()) == flows[NAMES[i]+'_to_'+NAMES[3-i]]['count'],
              'functional event count')
    functions = dict(checkpoint_counts=classes, transitions=flows,
                     forward_bits=dict(sites[1]), reverse_bits=dict(sites[2]))
    for name in NAMES[1:]:
        functions[name+'_births'] = sum(flows[k+'_to_'+name]['count'] for k in NAMES)
        functions[name+'_offspring'] = sum(flows[name+'_to_'+k]['count'] for k in NAMES)
    check(functional_births.keys() == fates.keys() == starts.keys(), 'terminal coverage')
    trail = io.StringIO()
    fw = csv.writer(trail, lineterminator='\n')
    fw.writerow(['birth', 'class', 'start', 'end', 'ticks', 'status', 'energy', 'slot', 'initial_sign', 'rule'])
    for birth, (start, label) in functional_births.items():
        end, reason, energy = fates[birth]
        check(start <= end <= 262144 and (reason == 'depleted') == (energy <= 0),
              'terminal timing')
        if label == 2:
            check(progress.get(birth, (start+1, 64, 0))[:2] == (end+1, energy), 'final tick')
        fw.writerow([birth, NAMES[label], start, end, end-start, reason, energy, *starts[birth]])
    functions['neighbor_row4_b_declines'] = dict(triggers)
    functions['parent_replay_different_destination_ticks'] = dict(differing_writes)
    functions['parent_replay_different_actions'] = 0
    access = {}
    for code in sorted(functional_codes):
        hits = []
        for bit in range(168):
            child = flip(code, bit)
            if not set(child[:8]) & set('25') and equivalent(child, ALT):
                hits.append(bit)
        access[code] = dict(children=parent_counts[code], bits=hits)
    functions['possible_edits_from_observed_source_tables'] = access
    result = dict(pool=POOL, arm='after', horizon=262144, source=CODE, neighbor=ALT,
                  functional=functions, total_births=births[1], recorded_births=len(records),
                  source_births=sum(y == 1 for y, t in records.values()),
                  neighbor_births=sum(y == 2 for y, t in records.values()),
                  checkpoint_counts=checkpoints, transitions=transitions,
                  historical_ledger_sha256=sha256(raw).hexdigest(),
                  monitor_sha256=sha256(observed).hexdigest())
    return {'births.csv': output.getvalue(), 'fates.csv': trail.getvalue(),
            'transitions.csv': transitions_log.getvalue(), 'lives.csv': trace.getvalue(),
            'summary.json': json.dumps(result, indent=2)+'\n'}


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--write', action='store_true')
    args = cli.parse_args()
    for name, text in report().items():
        target = HERE/name
        if args.write:
            target.write_bytes(text.encode('ascii'))
        check(target.read_bytes() == text.encode('ascii'), name+' differs')
        print(name, len(text))
