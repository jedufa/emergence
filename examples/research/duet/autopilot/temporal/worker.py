"""Generate a small hook into the immutable prospective driver for time-bounded interventions."""
from pathlib import Path
from prospect.build import ROOT,build,sha
from prospect.sim import Session,require,decode,verify_arm,brief

HERE=Path(__file__).parent
EXTRA='enter release minimum_during tick_min_during minimum_after tick_min_after eligible changed'.split()
def compile_exe(exe):
    original=(ROOT/'prospect/native.cpp').read_text()
    edits=[('int main(int argc,char** argv){',(HERE/'pulse.hpp').read_text()+'\nint main(int argc,char** argv){'),
           ('while(std::cin>>f>>request){','''int a,b,lag,use;
    while(std::cin>>f>>request>>a>>b>>lag>>use){
        if (a<0 || a>=b || b>14400 || lag<3 || lag>4 || (use && request!=8)) return 8;'''),
           ('restrict_third=(request==8);','restrict_third=(request==8 && !use);'),
           ('Vote w(source,mode);','Pulse w(source,mode,a,b,lag,use); if(!a) w.enter=z->live();'),
           ('        std::cout.flush();','        w.emit(); std::cout.flush();')]
    for old,new in edits:
        require(original.count(old)==1,'native driver changed')
        original=original.replace(old,new)
    driver=exe.parent/'timed.cpp'
    driver.write_text(original)
    build(exe,driver=driver)
    return sha(original.encode())

def check(record,start,field,param):
    kind,a,b,lag=param
    require(kind in ('intact','full','pulse') and 0<=a<b<=14400 and lag in (3,4),'invalid substitution')
    m=0 if kind=='intact' else 8
    r=record['branch']
    require(record['params']==list(param),'wrong time intervention')
    verify_arm(r,start,field,m)
    v=record['stats']
    c=brief(r)
    require(v.keys()==set(EXTRA) and all(type(x) is int for x in v.values()),'timing schema')
    if kind=='pulse':
        require(0<=c['altered']==v['changed']<=v['eligible']<=512*(b-a),'change accounting')
        for row in r['rows']:
            t=int(row['start'])-57600
            if t>=b or t+int(row['ticks'])<=a: require(int(row['altered'])==0,'changed outside pulse')
    else: require(v['eligible']==v['changed']==0,'unexpected change in reference')
    for k,t in [('enter',a),('release',b)]:
        n=v[k]
        require(-1<=n<=512 and (n==-1)==(c['ticks']<t),'invalid landmark')
        if t==0: require(n==start['census']['living'],'start census')
        if t and t%3600==0 and n>=0: require(n==c['active'][t//3600-1],'census mismatch')
    for low,at,lo,hi in [('minimum_during','tick_min_during',a,b),('minimum_after','tick_min_after',b,14400)]:
        if c['ticks']<=lo: require(v[low]==v[at]==-1,'unobserved minimum')
        else: require(lo<v[at]<=min(hi,c['ticks']) and 0<=v[low]<=512,'minimum time')
    return dict(**c,**v,kind=kind,begin=a,stop=b,lag=lag)

class Timed(Session):
    def probe(self,field,param):
        kind,a,b,lag=param
        require(0<=a<b<=14400 and lag in (3,4) and kind in ('intact','full','pulse'),'bad probe')
        m=int(kind!='intact')*8
        self.send(f'{field} {m} {a} {b} {lag} {int(kind=="pulse")}')
        rows=[decode(self.line(),self.start) for _ in range(4)]
        head,*vals=self.line().split(',')
        require(head=='OBS','missing timing')
        stats=dict(zip(EXTRA,map(int,vals),strict=True))
        record=dict(params=list(param),stats=stats,branch=dict(seed=self.seed,field=field,mode=m,rows=rows))
        check(record,self.start,field,param)
        return record
