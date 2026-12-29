#include "observe.hpp"
#define main structure_reference
#include "structure.cpp"
#undef main

namespace {
// Return 0 for other structures, 1 for a matching subtractor, 2 for
// a subtractor whose positive change favors gathering over resting.
int kind(const Arena& z,int j) {
    const auto& net=z.net[j];
    if (net.size()<2) return 0;
    const auto& a=net.units[0];
    const auto& b=net.units[1];
    if (a.self || b.self || !b.sense || a.sense*z.genes[j].edge(1,0,false)!=-b.sense) return 0;
    return 1+((b.out[5]-b.out[0])*b.sense>0);
}

struct Targets {
    unsigned src{}, rows{};
    bool subtract{};
};

// Structural test independent of the Python decoder. A destination
// must have exactly one recurrent parent, a direct copy of signed input.
Targets identify(const Arena& z,int j,bool wide) {
    if (!wide) {
        const int c=kind(z,j);
        return {c==2 ? 1u : 0u,c==2 ? 2u : 0u,c!=0};
    }
    const auto& net=z.net[j];
    Targets t;
    unsigned direct=0;
    for (int k=0;k<net.size();++k) {
        const auto& u=net.units[k];
        if (!u.sense || u.self) continue;
        int n=0,from=-1,link=0;
        for (int i=0;i<k;++i) {
            const int v=z.genes[j].edge(k,i,false);
            if (v) { ++n; from=i; link=v; }
        }
        if (!n) direct|=1u<<k;
        if (n!=1 || !(direct&(1u<<from)) || link*net.units[from].sense!=-u.sense) continue;
        t.subtract=true;
        if ((u.out[5]-u.out[0])*u.sense>0) {
            t.rows|=1u<<k;
            t.src|=1u<<from;
        }
    }
    assert(bool(t.rows&2u)==(kind(z,j)==2));
    return t;
}

void census_entry(Arena& z,int block,bool wide) {
    int any=0, subtract=0, directional=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto c=identify(z,j,wide);
        any+=z.net[j].size()>0;
        subtract+=c.subtract;
        directional+=c.rows!=0;
    }
    std::cout<<"phase "<<block*span<<' '<<z.live()<<' '<<any<<' '<<subtract<<' '<<directional<<'\n';
}

struct Contrast : Census {
    int code;
    bool wide;
    long available{},carriers{},eligible{},delta{},altered{};
    Contrast(const Census& src,int c,bool all):Census(src),code(c),wide(all) {
        pool=false;
        frozen=true;
        q={};
    }
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& h=z.record[j];
            const auto& net=z.net[j];
            const auto family=identify(z,j,wide);
            const bool match=family.rows!=0;
            if (match) {
                ++carriers;
                const int now=h.age ? h.back(1) : 0;
                const int past=h.age>=2 ? h.back(2) : 0;
                for (int k=0;k<net.size();++k) {
                    const int sense=net.units[k].sense;
                    if (family.src&(1u<<k))
                        assert(net.h[k]==std::clamp(sense*now,-limit,limit));
                    if (family.rows&(1u<<k))
                        assert(net.h[k]==std::clamp(sense*(now-std::min(past,limit)),-limit,limit));
                }
            }
            int factual[kActions];
            int* dest=scores+j*kActions;
            std::copy_n(dest,kActions,factual);
            const int bite=h.age ? h.amounts[(h.age-1)%2] : 0;
            int values[6]{};
            std::copy(net.h.begin(),net.h.end(),values);
            if (bite>0 && net.size()) {
                ++eligible;
                int changed[6]{};
                net.apply(h.pre(1),changed,std::clamp(h.back(1)-bite,1,32767),limit);
                bool flips=false;
                for (int k=0;k<net.size();++k) {
                    const bool target=family.rows&(1u<<k);
                    flips|=target && sgn(changed[k])!=sgn(values[k]);
                    if (code==1 || (code==2 && target) || (code==3 && !target)) values[k]=changed[k];
                }
                delta+=flips;
            }
            if (code==4 || code==5) {
                for (int k=0;k<net.size();++k)
                    if ((code==4)==bool(family.rows&(1u<<k))) values[k]=0;
            }
            // The six historical interventions above are unchanged.
            // Additional controls use factual state and width billing.
            if (code==6 && match) {
                // Silence the first other output with no recurrent path
                // from the two comparator rows. Report exposure separately.
                bool linked[6]{};
                for (int k=0;k<net.size();++k) {
                    linked[k]=(family.rows|family.src)&(1u<<k);
                    for (int i=0;i<k;++i)
                        linked[k]|=linked[i] && z.genes[j].edge(k,i,false);
                    if (!linked[k]) {
                        ++available;
                        values[k]=0;
                        break;
                    }
                }
            }
            if (code==7 || code==8) {
                std::fill_n(values,6,0);
                int tmp[6]{};
                for (int lag=std::min(int(h.age),code-6);lag>0;--lag) {
                    net.apply(values,tmp,h.back(lag),limit);
                    std::copy_n(tmp,net.size(),values);
                }
            }
            if (code==9 && bite<0 && net.size())
                net.apply(h.pre(1),values,std::clamp(h.back(1)-bite,1,32767),limit);
            if (code==10) std::fill_n(values,6,0);
            net.scores(values,z.env.gain,dest);
            altered+=!std::equal(factual,factual+kActions,dest);
        }
        Census::charge(z,key,scores);
    }
};

void test_contrast(const Arena& src,const Census& meter,const Layout& environment,
                   int shift,int code,const std::string& path,bool expanded,bool wide) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Contrast>(meter,code,wide);
    const auto mutation=z->w.header()[kMutationCount];
    auto env=environment;
    if (shift) for (int j=0;j<kSites;++j) env.sites[j]=environment.sites[j^16];
    const auto c=play(*z,env,challenge,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(shift)+"-"+std::to_string(code));
    std::cout<<"case "<<shift<<' '<<code<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births
             <<' '<<c.risk<<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid<<' '
             <<w->carriers<<' '<<w->eligible<<' '<<w->delta<<' '<<w->altered;
    if (expanded) std::cout<<' '<<w->available;
    std::cout<<'\n';
}
}

#ifndef D4_CONTRAST_ONLY
int main(int argc,char** argv) {
    const bool wide=argc==6 && std::string(argv[5])=="wide";
    const bool expanded=wide || (argc==6 && std::string(argv[5])=="all");
    if (argc!=5 && !expanded) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm==3);
    const auto path=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,arm&1,arm&2);
    census_entry(*model,0,wide);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        census_entry(*model,i,wide);
        assert((expanded || c.active) && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,path+"entry");
    if (!model->live()) return std::cout.flush() ? 0 : 1;
    const auto original=gate::stats;
    for (int shift:{0,1}) for (int code=0;code<(expanded ? 11 : 6);++code) {
        gate::stats=original;
        test_contrast(*model,*meter,env,shift,code,path,expanded,wide);
    }
    return std::cout.flush() ? 0 : 1;
}
#endif
