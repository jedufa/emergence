"""Private serial CPU build with a selectable diagonal and exact lag replay."""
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
    # Observe the native score separately from the memory adjustment.
    text=cu.read_text()
    text=old.opening.replace(cu,text,'__device__ int controller_action(',
                             'int score_capture[7]{};\n__device__ int controller_action(')
    text=old.opening.replace(cu,text,'        if (action == 5) score += gather_offset;',
            '        if (action == 5) score += gather_offset;\n        score_capture[action]=score;')
    cu.write_text(text)
    replace('growth/genome.hpp',[
        ('namespace growth {','namespace diagonal { bool enabled{}; int regime{}; }\nnamespace growth {'),
        ('struct Unit {','struct Unit {\n    int self{};'),
        ('u.sense=sgn(g.get(input(i)));',
         'u.sense=sgn(g.get(input(i)));\n            u.self=diagonal::enabled ? sgn(g.get(link(i,i))) : 0;'),
        ('int x,int bound=limit) const {','int x,int bound=limit,bool no_self=false) const {'),
        ('int value=u.sense*x;', 'int value=u.sense*x+(no_self ? 0 : u.self*before[i]);'),
    ])
    replace('growth/field.hpp',[
        ('struct Trace {','''struct Trace {
    std::array<std::array<int,6>,7> stored{};
    void remember(const Circuit& net) {
        auto& pre=stored[age%7];
        std::copy(net.h.begin(),net.h.end(),pre.begin());
    }
    const int* pre(int lag) const {
        assert(lag>0 && lag<=7 && lag<=age);
        return stored[(age-lag)%7].data();
    }'''),
        ('bool pad=false) const {','bool pad=false,int regime=0) const {'),
        ('''        std::fill_n(a[0],width,0);
        int prev=0;
        for (int i=std::min({net.size(),age,pad ? net.size() : keep});i>=1;--i) {
            net.apply(a[prev],a[1-prev],i==change ? replacement : back(std::min(i,keep)),bound);
        ''','''        assert(width<=6 && change<=7);
        const bool prefix=diagonal::enabled && !regime && !pad && keep==128;
        const int steps=prefix ? std::min(age,7) : std::min({6,age,pad ? 6 : keep});
        if (prefix && steps) std::copy_n(pre(steps),width,a[0]);
        else std::fill_n(a[0],width,0);
        int prev=0;
        for (int i=steps;i>=1;--i) {
            net.apply(a[prev],a[1-prev],i==change ? replacement : back(std::min(i,keep)),bound,regime==2);
        '''),
        ('if (test.keep<net.size() || (test.replace && test.replace<=std::min(net.size(),h.age))) {',
         'if (diagonal::regime || test.keep<net.size() || (test.replace && test.replace<=h.age)) {'),
        ('test.replace,x,test.pad);','test.replace,x,test.pad,diagonal::regime);'),
        ('if (net.size()<lag) assert(act[0]==act[1]);',
         'if (net.size()<lag && std::none_of(net.units.begin(),net.units.end(),[](auto u){return u.self!=0;})) assert(act[0]==act[1]);'),
        ('z.net[j].step(x,env.bound);','z.record[j].remember(z.net[j]);\n                    z.net[j].step(x,env.bound);'),
    ])


def build(root,mode):
    return old.opening.build(root,mode,HERE/'experiment.cpp',customize=customize)
