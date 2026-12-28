"""Supply narrowly scoped hooks in the disposable signed-feedback CPU build."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.duplication.feedback import driver

opening = driver.old.opening


def customize(cu, level, directory, alternate):
    driver.customize(cu, level, directory, alternate)

    def edit(name, *pairs):
        path = directory.parent / name
        text = path.read_text()
        for old, new in pairs:
            text = opening.replace(path, text, old, new)
        path.write_text(text)

    edit('duplication/feedback/experiment.cpp',
         ('int main(int argc,char** argv)', 'int archived_feedback(int argc,char** argv)'))
    edit('growth/genome.hpp',
         ('struct Circuit {', '''struct Circuit {
    #include "../duplication/delay/queues.hpp"'''),
         ('units.resize(g.size());', 'clear_timing();\n        units.resize(g.size());'))
    edit('upkeep/price.hpp',
         ('[](int,int width) { return width; }',
          '[&](int j,int width) { return width+z.net[j].slots; }'),
         ('assert(0<=due && due<=width);',
          'assert(due>=width && due<=60 && denom==128);'))
    edit('growth/field.hpp',
         ('((env.kind==signal || env.delay<=2) &&', '((env.kind==signal || env.delay<=4) &&'),
         ('if (extra::cut || test.keep<net.size() ||',
          '''if constexpr (requires { observer.score(z,j,dest,q); })
                observer.score(z,j,dest,q);
            else if (extra::cut || test.keep<net.size() ||'''),
         ('                inspect(z,env,j,shadow,key,score+j*kActions,q,test.constant);',
          '''                if constexpr (requires { observer.target; }) ++q.checks;
                else inspect(z,env,j,shadow,key,score+j*kActions,q,test.constant);'''),
         ('z.net[j].step(x,env.bound,extra::observed[j]);',
          'z.net[j].advance(x,env.bound,extra::observed[j]);'))


def build(root, mode):
    return opening.build(root, mode, HERE/'study.cpp', customize=customize)
