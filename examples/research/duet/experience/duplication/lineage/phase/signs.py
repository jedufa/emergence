"""Compare mixing before and after the hidden sign gate, with private collision counts."""
import argparse
from pathlib import Path

if __package__:
    from . import run as phase
else:
    import run as phase
first, table, require, w = phase.first, phase.table, phase.require, phase.w
FIELDS, PERIODS, DATA = phase.FIELDS, phase.PERIODS, phase.DATA

TABLES=['signs.csv','witness.csv']
ARMS=['raw','signs']
HEADER=['period','field','arm',*first.ENDPOINTS,'changed_signs','changed_scores','exact_checks',
        'disagreement','sign_error','input_error','unique','action_error','witness','sha256']
VOTE=['tick','action','value',*['h'+str(i) for i in range(6)]]
WITNESS=['period','field','arm','id',*['x'+str(i) for i in range(16)],'sign_code',
         *['w'+str(i) for i in range(6)],'divisor',*[s+'_'+k for s in ('a','b') for k in VOTE]]


def customize(cu,level,directory,alternate):
    first.customize(cu,level,directory,alternate)
    path=directory.parent/'duplication/world.cpp'
    old='#include "lineage/function/assay.hpp"'
    text=w.r.opening.replace(path,path.read_text(),old,
         old+'\n#include "lineage/phase/readout.hpp"\n#include "lineage/phase/signs.hpp"')
    before='''        const Habitat next(field,interleaved,2,limit,60);
        for (int arm=0;arm<functional::arm_count;++arm)
            functional::challenge(*z,w,next,base,arm);'''
    after='''        for (int period:{2,3,4}) {
            const Habitat next(field,interleaved,period,limit,60);
            signs::challenge(*z,w,next,base,0);
            signs::challenge(*z,w,next,base,1);
        }'''
    flag='#define DUET_AGE_BINS\n' if alternate else ''
    path.write_text(flag+'#include <map>\n'+w.r.opening.replace(path,text,before,after))
    # In the temporary host copy only, record the controller's actual
    # input vector and whether its highest action score was unique.
    src=cu.read_text()
    old='__device__ int controller_action('
    capture='''struct SignCapture {
    std::uint64_t id,tick;
    std::int8_t x[kFeatures];
    int action;
    bool unique;
};
SignCapture sign_capture[kCapacity];
bool sign_tracing=false;
'''
    src=w.r.opening.replace(cu,src,old,capture+old)
    old='    int ties = 0;'
    src=w.r.opening.replace(cu,src,old,'    bool sign_unique=true;\n'+old)
    old='        if (score > selected_score) {'
    src=w.r.opening.replace(cu,src,old,
          '        if (score>=selected_score) sign_unique=(score>selected_score);\n'+old)
    old='    return selected;\n}\n\n__device__ __forceinline__ std::uint16_t movement_target('
    capture='''    if (sign_tracing) {
        auto& dst=sign_capture[slot];
        dst.id=ids[slot];
        dst.tick=header[kNextAbsoluteTick];
        dst.action=selected;
        dst.unique=sign_unique;
        for (int k=0;k<kFeatures;++k) dst.x[k]=features[k];
    }
'''
    cu.write_text(w.r.opening.replace(cu,src,old,capture+old))


def export(out,rows,digest):
    direct=[]
    witnesses=[]
    for kind,p,f,n,*counts in rows:
        row=[p,f,ARMS[int(n)],*counts]
        if kind=='witness':
            require(len(row)==len(WITNESS),'witness columns')
            witnesses.append(row)
        else:
            require(kind=='result','raw record type')
            direct.append([*row,digest(f'.{p}.{f}.{n}')])
            require(len(direct[-1])==len(HEADER),'wrong output width')
    (out/'signs.csv').write_bytes(w.a.encode(HEADER,direct))
    (out/'witness.csv').write_bytes(w.a.encode(WITNESS,witnesses))


def sign(x):
    return int(x>0)-int(x<0)


def verify(folder,stage=DATA):
    prior={(r['field'],r['period']):r for r in table(stage/'readout.csv') if r['arm']=='linear'}
    results=table(folder/'signs.csv')
    witnesses=table(folder/'witness.csv')
    expected=[(str(f),str(p),arm) for f in FIELDS for p in PERIODS
              for arm in ARMS]
    require([(r['field'],r['period'],r['arm']) for r in results]==expected,'coverage')
    seen=[]
    for r in results:
        f,p,arm=r['field'],r['period'],r['arm']
        n,t,d,b,paid,x=map(int,(r[k] for k in first.ENDPOINTS))
        require(0<=n<=512 and 1<=t<=14400 and (not n or t==14400) and
                t<=d<=512*t and 0<=b<=d and 0<=paid<=d and not x,'native counts')
        require(w.a.DIGEST.fullmatch(r['sha256']),'digest')
        q={k:int(r[k]) for k in HEADER[9:-1]}
        require(0<=q['changed_scores']<=q['changed_signs']<=q['exact_checks']<=d,'changes')
        require(0<=q['action_error']<=q['input_error']<=q['sign_error']<=
                q['disagreement']<=q['exact_checks'],'nested classification error')
        require(q['action_error']<=q['unique']<=q['exact_checks'] and
                q['witness']==int(q['action_error']>0),'action audit')
        if arm=='raw':
            ctrl=prior[f,p]
            require(all(r[k]==ctrl[k] for k in [*first.ENDPOINTS,'sha256','exact_checks',
                    'changed_signs','changed_scores']),'unquantized control')
        else:
            require(not q['action_error'],'quantized inputs must fix uniquely winning action')
        if q['witness']: seen.append((p,f,arm))
    require([(r['period'],r['field'],r['arm']) for r in witnesses]==seen,'witness coverage')
    for r in witnesses:
        weights=[int(r['w'+str(i)]) for i in range(6)]
        votes=[]
        for s in ['a','b']:
            values=[int(r[s+'_h'+str(i)]) for i in range(6)]
            numerator=sum(x*y for x,y in zip(weights,values))
            code=0
            for v in values: code=3*code+sign(v)+1
            require(code==int(r['sign_code']) and numerator==int(r[s+'_value']) and
                    numerator%int(r['divisor'])==0,'witness arithmetic')
            votes.append(sign(numerator))
        require(votes[0]!=votes[1] and r['a_action']!=r['b_action'] and
                int(r['a_tick'])<int(r['b_tick']),'no action contradiction')
    print('Raw controls, sign comparisons and exact collision accounting passed.')


def simulate(out,mode,stage=DATA):
    rows,digest=first.execute(out,mode,customize,'sign-gate study')
    export(out,rows,digest)
    verify(out,stage)


def compare(main,alt):
    return phase.compare(main,alt,tables=TABLES,reexport=export,validate=verify)


def check():
    verify(DATA)
    phase.check_receipts('sign_receipts.csv',TABLES)
    for r in table(DATA/'signs.csv'):
        print(r['field'],r['period'],r['arm'],r['active'],r['input_error'],r['action_error'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',type=Path,help='new output directory for two CPU builds')
    a=p.parse_args()
    check()
    if a.replay:
        a.replay.mkdir()
        main,alt=a.replay/'main',a.replay/'alt'
        simulate(main,'main')
        simulate(alt,'alt')
        require(compare(main,alt)==(DATA/'sign_receipts.csv').read_bytes(),'replay drift')
        print('Reproduced both raw manifests and all sign tables.')
