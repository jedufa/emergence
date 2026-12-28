"""Supply a raw start reading or its duplicate on a disposable serial build."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.outcomes import driver as source

opening=source.sensor.old.opening


def customize(cu,level,directory,alternate):
    source.customize(cu,level,directory,alternate)
    def patch(name,*edits):
        path=directory.parent/name
        text=path.read_text()
        for before,after in edits:
            text=opening.replace(path,text,before,after)
        path.write_text(text)
    patch('growth/genome.hpp',
        ('int x,int bound=limit,int aux=0) const {','int x,int bound=limit,int aux=0,int mask=0) const {'),
        ('int value=u.sense*x+u.extra_sense*aux;', '''const bool opposed=u.sense*u.extra_sense==-1;
            const bool replace=mask==1 || (mask==2 && opposed) || (mask==3 && !opposed);
            int value=u.sense*x+u.extra_sense*(replace ? x : aux);'''))
    patch('growth/field.hpp',
        ('case 1: extra::observed[j]=delta;', 'case 1: extra::observed[j]=before[j];'),
        ('case 2: extra::observed[j]=sgn(intake[j]);', 'case 2: extra::observed[j]=int(e[j]);'),
        ('cut==1 ? 0 : aux_back(cut==2 && i==2 ? 1 : std::min(i,keep))',
         'aux_back(std::min(i,keep)),cut'))
    patch('duplication/feedback/experiment.cpp',
        ('law>4','law>2'),
        ('if (b==1) { test.replace=3;', 'if (b==1 && !extra::law) { test.replace=3;'),
        ('extra::cut=b==2 ? 1 : b==3 ? 2 : 0;', 'extra::cut=b==2 ? 1 : b==3 ? 2 : (b==1 && extra::law ? 3 : 0);'),
        ('        ++checks;', '''        ++checks;
        // Cross-check replay with the physical diploid values, independent of
        // the expressed link list and the primary recurrence implementation.
        if (j%16==3 && net.size()>0) {
            const auto& g=z.genes[j];
            for (int mask=0;mask<=3;++mask) {
                int prev[6]{},curr[6]{},seen[6]{};
                for (int i=std::min(h.age,6);i>=1;--i) {
                    const int end=h.back(i),start=h.aux_back(i);
                    if (extra::law==2) assert(start==end);
                    if (extra::law==1 && i<h.age) assert(start==h.back(i+1));
                    for (int k=0;k<g.size();++k) {
                        const int u=sgn(g.get(input(k))),v=sgn(g.get(rank(k)));
                        const bool opposite=u && u==-v;
                        const bool same=mask==1 || (mask==2 ? opposite : mask==3 && !opposite);
                        int y=extra::law ? v*(same ? end : start) : 0;
                        y+=u*end;
                        for (int m=0;m<k;++m) y+=prev[m]*sgn(g.get(link(k,m)));
                        curr[k]=std::clamp(y,-1023,1023);
                    }
                    std::copy_n(curr,g.size(),prev);
                }
                h.replay(net,limit,seen,128,0,0,false,mask);
                assert(std::equal(prev,prev+g.size(),seen));
            }
        }'''),
        ('for (const auto& u:net.units) sensor_rows+=u.extra_sense!=0;',
         '''for (const auto& u:net.units) {
            sensor_rows+=u.extra_sense!=0;
            extra::changed+=u.extra_sense*u.sense==-1;
        }'''))


def build(root,mode):
    return opening.build(root,mode,HERE.parent/'feedback/experiment.cpp',customize=customize)
