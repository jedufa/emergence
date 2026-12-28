"""Classify unrolled responses, rank them on actual score changes, and remove access selectively."""
from pathlib import Path
from prospect.build import ROOT,sha,build
from prospect.sim import Session,require,decode,verify_arm,brief
HERE=Path(__file__).parent
OPS=('intact','full','all','known','other','remove','keep','fourth')
ZERO=[0]*7

def compile_exe(exe):
    original=(ROOT/'prospect/native.cpp').read_text()
    edits=[('int main(int argc,char** argv){',(HERE/'filter.hpp').read_text()+'\nint main(int argc,char** argv){'),
           ('while(std::cin>>f>>request){','''int op;
    while(std::cin>>f>>op){
        if(op<0||op>7) return 7;
        Signature sig;
        for(int& v:sig) if(!(std::cin>>v)) return 8;
        request=op==0?0:8;'''),
           ('restrict_third=(request==8);','restrict_third=(op==1);'),
           ('Vote w(source,mode);','Filter w(source,mode,op,sig);'),
           ('        std::cout.flush();','        w.emit(); std::cout.flush();')]
    for old,new in edits:
        require(original.count(old)==1,'native driver changed')
        original=original.replace(old,new)
    driver=exe.parent/'filtered.cpp'
    driver.write_text(original)
    build(exe,driver=driver)
    return sha(original.encode())

def check(record,start,field,param):
    label,target=param
    require(record['params']==[label,target] and label in OPS and len(target)==7,'probe identity')
    r=record['branch']
    verify_arm(r,start,field,0 if label=='intact' else 8)
    counts=record['interactions']
    require((label=='intact' or not counts) and len(counts)==len({tuple(c[:-1]) for c in counts}),'profile scope')
    c=brief(r)
    require(all(len(row)==8 and all(type(t)==int for t in row) and row[0] in [0,1] and row[-1]>0 for row in counts)
            and sum(row[-1] for row in counts)<=6*c['decisions'],'invalid counts')
    return dict(**c,op=label,signature=target,interactions=counts)

class Filtered(Session):
    def probe(self,field,param):
        label,target=param
        require(label in OPS and len(target)==7 and all(type(t)==int and abs(t)<128 for t in target),'invalid intervention')
        self.send(' '.join(map(str,[field,OPS.index(label),*target])))
        rows=[decode(self.line(),self.start) for _ in range(4)]
        changes=[]
        while True:
            line=self.line()
            if line=='END': break
            key,*v=line.split(',')
            require(key=='SIG' and len(v)==8,'profile format')
            changes.append(list(map(int,v)))
        result=dict(params=[label,target],interactions=changes,
                    branch=dict(seed=self.seed,field=field,mode=0 if label=='intact' else 8,rows=rows))
        check(result,self.start,field,param)
        return result
