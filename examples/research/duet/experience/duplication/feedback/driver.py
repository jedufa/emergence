"""Inject an extra post-action input into an isolated copy of the CPU study."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication import run as old
from examples.research.duet.experience.duplication.lineage.run import customize as main_only


def customize(cu,level,directory,alternate):
    main_only(cu,level,directory,alternate)
    def replace(name,pairs):
        p=directory.parent/name
        text=p.read_text()
        for a,b in pairs:
            text=old.opening.replace(p,text,a,b)
        p.write_text(text)
    replace('growth/genome.hpp',[
        ('struct Unit {','struct Unit {\n    int extra_sense{};'),
        ('u.sense=sgn(g.get(input(i)));',
         'u.sense=sgn(g.get(input(i)));\n            u.extra_sense=sgn(g.get(rank(i)));'),
        ('int x,int bound=limit) const {','int x,int bound=limit,int aux=0) const {'),
        ('int value=u.sense*x;', 'int value=u.sense*x+u.extra_sense*aux;'),
        ('void step(int x,int bound) {','void step(int x,int bound,int aux=0) {'),
        ('apply(h.data(),tmp,x,bound);','apply(h.data(),tmp,x,bound,aux);'),
        ('v[i]=units[i].sense!=0;', 'v[i]=units[i].sense!=0 || units[i].extra_sense!=0;'),
    ])
    replace('growth/field.hpp',[
        ('namespace growth {', '#include "../duplication/feedback/sensor.hpp"\nnamespace growth {'),
        ('struct Trace {','''struct Trace {
    std::array<int,128> auxiliary{};
    int aux_back(int lag) const {
        assert(lag>=1 && lag<=128 && lag<=age);
        return auxiliary[(age-lag)%128];
    }'''),
        ('int fee=0) {','int fee=0,int aux=0) {\n        auxiliary[age%128]=aux;'),
        ('bool pad=false) const {','bool pad=false,int cut=0) const {'),
        ('back(std::min(i,keep)),bound);',
         'back(std::min(i,keep)),bound,cut==1 ? 0 : aux_back(cut==2 && i==2 ? 1 : std::min(i,keep)));'),
        ('if (test.keep<net.size() ||','if (extra::cut || test.keep<net.size() ||'),
        ('test.replace,x,test.pad);','test.replace,x,test.pad,extra::cut);'),
        ('        levels::split_fee(z,actions);',
         '        levels::split_fee(z,actions);\n        extra::observe(site,actions,intake,key);'),
        ('z.net[j].step(x,env.bound);','z.net[j].step(x,env.bound,extra::observed[j]);'),
        ('z.record[j].push(x,site[j],intake[j],fee);','z.record[j].push(x,site[j],intake[j],fee,extra::observed[j]);'),
    ])
    # The control path keeps rank dormant and agrees on structural depth too.
    replace('growth/genome.hpp',[
        ('namespace growth {','namespace extra { extern int law; }\nnamespace growth {'),
        ('u.extra_sense=sgn(g.get(rank(i)));','u.extra_sense=extra::law ? sgn(g.get(rank(i))) : 0;'),
    ])


def build(root,mode):
    return old.opening.build(root,mode,HERE/'experiment.cpp',customize=customize)
