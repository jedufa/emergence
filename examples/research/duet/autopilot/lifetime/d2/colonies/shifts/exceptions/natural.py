"""Reconstruct local decisions for two selected endpoint genomes.

A loss must follow a pause that started under reverse mode with negative
food. Only one of rule change and misleading payment can then explain a
loss at the positive cue. The alternative action flips preference on the
next uninterrupted step. It is not a second population trajectory.
"""
from collections import Counter
import json
from pathlib import Path
import subprocess
import tempfile
from . import generate as g
from ..noise.read import machine, branch, check

CASES = {9300204: 6, 9300249: 7}


def original(pool):
    path = g.HERE/'repeat/ledger/9300192.txt'
    prefix = (f'{pool} '.encode(), f'b {pool} '.encode())
    lines = [line for line in path.read_bytes().splitlines(True) if line.startswith(prefix)]
    check(len(lines) == 9, 'missing snapshots')
    row = branch(lines[-1].decode(), 262144)
    check(row['noise'] == row['active'] == 1 and row['cut'] == 262144, 'wrong arm')
    return b''.join(lines), row


def instrument(draws):
    # Observers never change a cell, touch a random stream or follow a replaced slot.
    warm, body = g.driver(True).split('// Compiled after the four-state source.')
    edit = g.source.n.g.edit
    body = edit(body, '    int start=live;', '''
    struct Watch {
        bool target=false;
        int life=0, birth=0, blanks=0, oldrule=0, oldsign=0;
        bool started=false, pending=false;
    };
    Watch w[N];
    int serial=0, initial_count=0, births=0, started=0, choices=0, children=0;
    int deaths=0, displaced=0, returns=0, harmful=0, selected=0;
    const std::string target=id==9300204?"DRAW_A":"DRAW_B";
    const int test=id==9300204?6:7;
    int start=live;'''.replace('DRAW_A',draws[9300204]).replace('DRAW_B',draws[9300249]))
    body = edit(body, '    auto initial=stored(pop);', '''
    if(noise) for(int j=0;j<N;++j) if(pop[j].energy>0 && pop[j].g.text()==target) {
        w[j]={true,-j-1,0};
        ++initial_count;
    }
    auto initial=stored(pop);''')
    body = edit(body, 'int cue=0, paid=x.sign;', '''auto& o=w[j];
                bool first=x.first;
                int cue=0, paid=x.sign;''')
    body = edit(body, '                    ++a.gaps;', '''                    ++o.blanks;
                    o.oldrule=x.rule;
                    o.oldsign=x.sign;
                    ++a.gaps;''')
    body = edit(body, '                a.takes+=grab;', '''
                if(o.target) {
                    if(!o.started) {o.started=true; ++started;}
                    ++choices;
                    children+=x.energy+net>=128;
                    deaths+=x.energy+net<=0;
                    if(o.pending) {
                        std::cerr<<"next "<<o.life<<' '<<tick+1<<' '<<u<<' '<<x.energy
                                 <<' '<<cue<<' '<<grab<<' '<<net<<' '<<dst<<'\\n';
                        o.pending=false;
                    }
                    if(first) {
                        ++returns;
                        if(grab && net<0) {
                            ++harmful;
                            if(u==test) {
                                ++selected;
                                if(o.oldrule && o.oldsign==-1) {
                                    std::cerr<<"loss "<<o.life<<' '<<o.birth<<' '<<j<<' '
                                        <<tick+1<<' '<<o.blanks<<' '<<x.rule<<' '<<x.sign
                                        <<' '<<(paid!=x.sign)<<' '<<u<<' '<<x.energy<<' '
                                        <<cue<<' '<<grab<<' '<<net<<' '<<dst<<'\\n';
                                    o.pending=x.energy+net>0;
                                }
                            }
                        }
                    }
                    if(cue) o.blanks=0;
                }
                a.takes+=grab;''')
    body = edit(body, '                pop[slot]=child;', '''
                ++serial;
                if(w[slot].target && pop[slot].energy>0) {
                    ++displaced;
                    if(w[slot].pending) std::cerr<<"out "<<w[slot].life<<'\\n';
                }
                bool target_child=noise && child.g.text()==target;
                births+=target_child;
                w[slot]={target_child,serial,tick+1};
                pop[slot]=child;''')
    body = edit(body, '    }\n}\nint main(', '''    }
    if(noise) std::cerr<<"total "<<initial_count<<' '<<births<<' '<<started<<' '<<choices
        <<' '<<children<<' '<<deaths<<' '<<displaced<<' '<<returns<<' '<<harmful
        <<' '<<selected<<'\\n';
}
int main(''')
    return warm + '// Compiled after the four-state source.' + body


def parse(pool, row, log):
    m = machine(row['draw'], 1)
    state = CASES[pool]
    take, miss, hit = m[state][2]
    check(take and miss == hit and m[miss][2][0] and not m[miss][0][0], 'preference')
    kinds = ('exception', 'change')
    fields = ('losses opportunities gathers actual_net switch_net difference '
              'new_pause death displaced end').split()
    scores = {k:Counter(dict.fromkeys(fields, 0)) for k in kinds}
    interrupted = {}
    seen, reached, pending, examples = {}, {}, {}, {}
    for line in log.splitlines():
        label, *values = line.split()
        args = list(map(int,values))
        if label == 'total':
            names = ('initial births started choices offspring deaths displaced first_returns '
                     'harmful_returns harmful_at_state').split()
            total = dict(zip(names, args, strict=True))
            continue
        life = args[0]
        if label == 'loss':
            names = ('life birth_tick slot tick blanks rule sign shock state energy '
                     'cue gather net destination').split()
            e = dict(zip(names, args, strict=True))
            k = kinds[1-e['shock']]
            check(e['shock']==e['rule'] and e['sign']==2*e['rule']-1 and
                  args[-4:]==[1,1,-10,miss] and e['state']==state, 'wrong first return')
            check(life not in pending and 1 <= e['blanks'] <= 5, 'history')
            e.update(previous_rule=1, previous_sign=-1)
            scores[k]['losses'] += 1
            seen.setdefault(life,set()).add(k)
            if e['energy']<=10:
                scores[k]['death'] += 1
                interrupted.setdefault(k, dict(loss=e, reason='death'))
            else:
                pending[life] = k,e
            continue
        k,e = pending.pop(life)
        s = scores[k]
        if label=='out':
            s['displaced'] += 1
            interrupted.setdefault(k, dict(loss=e, reason='displaced'))
            continue
        _,tick,u,energy,cue,grab,net,dst = args
        check(label=='next' and tick==e['tick']+1 and u==miss and energy==e['energy']-10,
              'discontinuous life')
        if not cue:
            s['new_pause'] += 1
            interrupted.setdefault(k, dict(loss=e, reason='new_pause'))
            continue
        change_net = (6 if cue==e['sign'] else -10) if cue==-1 else -1
        check(grab==(cue==1) and net==((6 if cue==e['sign'] else -10) if grab else -1)
              and dst==m[u][cue+1][1+int(net>0)], 'next choice')
        s['opportunities'] += 1
        s['gathers'] += grab
        s['actual_net'] += net
        s['switch_net'] += change_net
        s['difference'] += net-change_net
        reached.setdefault(life,set()).add(k)
        examples.setdefault(k,dict(loss=e, next_action=dict(tick=tick, state=u, energy=energy,
            cue=cue, gather=grab, net=net, destination=dst, switch_net=change_net)))
    for k,e in pending.values():
        check(e['tick']==262144, 'unresolved loss')
        scores[k]['end'] += 1
        interrupted.setdefault(k, dict(loss=e, reason='end'))
    for k,s in scores.items():
        check(s['losses']==sum(s[j] for j in ('opportunities','new_pause','displaced','death','end')),
              'missing outcome')
        s['individuals'] = sum(k in which for which in seen.values())
        s['individuals_with_opportunity'] = sum(k in which for which in reached.values())
    # Prefer the first immediate signed response for each type. If none
    # occurred, keep the first interrupted event and its cause.
    for k,e in interrupted.items():
        examples.setdefault(k,e)
    total['final'] = row['hist'][row['draw']]
    check(total['initial']+total['births']==total['deaths']+total['displaced']+total['final'],
          'genotype continuity')
    return dict(code=row['draw'], state=state, after_either_payment=miss, complete_replay=True,
                genotype=total, events=scores, both_losses=sum(len(x)==2 for x in seen.values()),
                both_opportunities=sum(len(x)==2 for x in reached.values()), first_examples=examples)


def study():
    data = {pool:original(pool) for pool in CASES}
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)/'watch.cpp'
        source.write_text(instrument({i:r['draw'] for i,(_,r) in data.items()}))
        exe = g.BASE.build(source.parent, True, source)
        out = {}
        for i,(expected, row) in data.items():
            run = subprocess.run([exe,str(i),str(i+1)], capture_output=True, check=True)
            check(run.stdout==expected, 'warmup, clean or exposed replay drift')
            out[i] = parse(i, row, run.stderr.decode())
    return out


if __name__ == '__main__':
    print(json.dumps(study(), indent=2, sort_keys=True))
