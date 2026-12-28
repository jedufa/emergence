"""Measure state variables on a common deprivation trajectory and verify all shared prefixes."""
from pathlib import Path
from prospect.build import ROOT,sha,build
from prospect.sim import Session,require,decode,brief
from temporal.worker import check as verify_timing, EXTRA
HERE=Path(__file__).parent
TIMES=(256,320,384,448,512)
CHANNELS='living energy rich neighbors ready_pairs minority births'.split()
def compile_exe(exe):
    original=(ROOT/'prospect/native.cpp').read_text()
    edits=[('int main(int argc,char** argv){',(ROOT/'temporal/pulse.hpp').read_text()+'\n'+(HERE/'observations.hpp').read_text()+'\nint main(int argc,char** argv){'),
           ('while(std::cin>>f>>request){','''int b;
    while(std::cin>>f>>b){
        if(b<0 || b>14400) return 7;
        request=b?8:0;'''),
           ('restrict_third=(request==8);','restrict_third=(b==14400);'),
           ('Vote w(source,mode);','Meter w(source,mode,0,b?b:14400,3,b>0 && b<14400); w.enter=z->live();'),
           ('        std::cout.flush();','        w.emit(); std::cout.flush();')]
    for old,new in edits:
        require(original.count(old)==1,'native driver changed')
        original=original.replace(old,new)
    driver=exe.parent/'meter.cpp'
    driver.write_text(original)
    build(exe,driver=driver)
    return sha(original.encode())

def params(duration):
    return ('intact' if duration==0 else 'full' if duration==14400 else 'pulse',0,duration or 14400,3)
def verify(record,start,field,duration):
    require(duration in (*TIMES,0,14400),'invalid duration')
    result=verify_timing(record,start,field,params(duration))
    frames=record['frames']
    require(len(frames)==len(TIMES),'incomplete meter')
    for t,v in zip(TIMES,frames):
        require(set(v)==set(CHANNELS) and all(type(x)==int and x>=0 for x in v.values()),'census schema')
        n=v['living']
        require(n<=512 and v['rich']<=n and v['minority']*2<=n and v['ready_pairs']<=v['neighbors']<=2*n
                and v['energy']>=60*v['rich'],'invalid state census')
        if result['ticks']<t: require(not any(v.values()),'census after death')
        if duration==t: require(n==max(0,result['release']),'wrong release census')
    return result
class Meter(Session):
    def measure(self,field,duration):
        self.send(f'{field} {duration}')
        rows=[decode(self.line(),self.start) for _ in range(4)]
        frames=[]
        for _ in TIMES:
            head,*values=self.line().split(',')
            require(head=='SNAP','missing state observation')
            frames.append(dict(zip(CHANNELS,map(int,values),strict=True)))
        head,*vals=self.line().split(',')
        require(head=='OBS','missing timing')
        stats=dict(zip(EXTRA,map(int,vals),strict=True))
        result=dict(params=list(params(duration)),stats=stats,frames=frames,
                    branch=dict(seed=self.seed,field=field,mode=8 if duration else 0,rows=rows))
        verify(result,self.start,field,duration)
        return result
