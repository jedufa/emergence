"""Supply the acting agent's own net change or harvest on disposable CPU builds."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.feedback import driver as sensor


def customize(cu,level,directory,alternate):
    sensor.customize(cu,level,directory,alternate)
    p=directory.parent/'growth/field.hpp'
    text=p.read_text()
    def change(a,b):
        nonlocal text
        text=sensor.old.opening.replace(p,text,a,b)
    change('int site[kCapacity],score', 'int before[kCapacity]{};\n    int site[kCapacity],score')
    change('            id[j]=w.ids()[j];','''            id[j]=w.ids()[j];
            before[j]=int(e[j]);
            if (z.record[j].age) assert(z.record[j].back(1)==before[j]);''')
    change('extra::observe(site,actions,intake,key);','''if (extra::law) {
            int nonempty=0;
            for (int j=0;j<kCapacity;++j) if (site[j]>=0) {
                nonempty+=intake[j]!=0;
                if (w.alive(j) && w.ids()[j]==id[j]) {
                    const int delta=int(e[j])-before[j];
                    const auto& hist=z.record[j];
                    assert(!hist.age || delta==int(e[j])-hist.back(1));
                    switch (extra::law) {
                        case 1: extra::observed[j]=delta; break;
                        case 2: extra::observed[j]=sgn(intake[j]); break;
                        case 3: extra::observed[j]=intake[j]; break;
                        case 4: extra::observed[j]=sgn(delta); break;
                        default: std::abort();
                    }
                }
            }
            extra::nonempty+=nonempty;
            extra::singletons+=nonempty==1;
            extra::eligible_ticks+=nonempty>1;
        }''')
    p.write_text(text)


def build(root,mode):
    return sensor.old.opening.build(root,mode,HERE.parent/'feedback/experiment.cpp',customize=customize)
