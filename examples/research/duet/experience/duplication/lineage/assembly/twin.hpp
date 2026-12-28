// Trace the second copy independently of the discovery observer's marker map.
struct Twin : Spare {
    static constexpr int loci[4]={31,36,45,47};
    int carry[kCapacity][2]{};
    bool checked[kCapacity]{};
    int predicted[kCapacity]{};
    long decisions[2][8]{},specific[2][8]{};
    long eligible_pairs[2]{},hidden_changes{},sign_changes{},contrast_changes{};
    bool found[5]{};
    std::ofstream first;

    explicit Twin(const std::string& path):Spare(path),first(path+".twin_first.csv") {
        first<<"criterion,agent,decision,age,marks0,marks1,history,live_h,removed_h,"
               "intact,older,later,both,good,bad,good_live,bad_live,good_removed,bad_removed\n";
        assert(first);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=z.genes[j];
        const auto tick=z.w.header()[kNextAbsoluteTick];
        for (int a:{0,1}) {
            const auto p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int which=int((bits>>a)&1u);
            int flags=carry[p][which];
            for (int i=0;i<4;++i)
                if (g.copy[a].read(loci[i])!=-1) flags&=~(1<<i);
            if (e.agent_id==114612 && a==1) {
                assert(!flags && tick==39025 && family[j].twin==1);
                flags=1;
            }
            if (e.agent_id==139957 && a==0) {
                assert(flags==1 && tick==47545 && family[j].twin==2);
                flags=15;
            }
            for (int i=0;i<4;++i) if (flags & (1<<i))
                assert(family[j].side[a][loci[i]] && g.copy[a].read(loci[i])==-1);
            carry[j][a]=flags;
        }
    }

    void charge(Arena& z,uint2 key,int* scores) {
        Spare::charge(z,key,scores);
        auto tick=z.w.header()[kNextAbsoluteTick];
        if (tick<47545) return;
        alignas(64) std::uint8_t sites[kStateBytes];
        bool prepared=false;
        for (int j=0;j<kCapacity;++j) {
            checked[j]=false;
            const int m=carry[j][0]|carry[j][1];
            if (!z.w.alive(j) || !(m&14)) continue;
            const int old=m&1;
            if (!prepared) {
                std::memcpy(sites,z.w.row,kStateBytes);
                for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
                prepared=true;
            }
            const auto& history=z.record[j];
            const auto& net=z.net[j];
            const int* real=scores+kActions*j;
            int base[kActions],h[128];
            net.scores(net.h.data(),z.env.gain,base);
            history.replay(net,limit,h,128);
            assert(net.size()>=4 && std::equal(net.h.begin(),net.h.end(),h));
            int good=-1,bad=-1;
            if (history.age>=3) {
                const int pos=(history.age-2)%2;
                const int debit=1+history.fees[pos],amount=history.amounts[pos],B=history.back(2);
                if (history.sites[pos]==int(z.w.positions()[j]) && std::abs(amount)>debit &&
                    history.back(3)+amount-debit==B && B+debit-std::abs(amount)>=1 &&
                    B+debit+std::abs(amount)<=limit) {
                    good=B+debit-std::abs(amount);
                    bad=B+debit+std::abs(amount);
                    ++eligible_pairs[old];
                }
            }
            int action[4],plus[4],minus[4],alt_h[128];
            bool contrast=false;
            for (int k=0;k<4;++k) {
                const int mask=(k&1 ? 1 : 0)|(k&2 ? 14 : 0);
                Pair alt=z.genes[j];
                for (int a:{0,1}) for (int i=0;i<4;++i)
                    if (mask & carry[j][a] & (1<<i)) alt.copy[a].bases[loci[i]]=0;
                Circuit c;
                c.express(alt,false);
                auto choose=[&](int prior) {
                    int v[128],score[kActions];
                    history.replay(c,limit,v,128,prior<0 ? 0 : 3,prior);
                    c.scores(v,z.env.gain,score);
                    if (k==2 && prior<0) {
                        std::copy_n(v,c.size(),alt_h);
                        for (int d=1;d<kActions;++d)
                            contrast|=score[d]-score[0]!=base[d]-base[0];
                    }
                    for (int d=0;d<kActions;++d) score[d]+=real[d]-base[d];
                    return controller_action(sites,j,memory::mask,key,0,score);
                };
                action[k]=choose(-1);
                plus[k]=minus[k]=-1;
                if (good>=0) {
                    plus[k]=choose(good);
                    minus[k]=choose(bad);
                    assert((history.back(3)==good || history.back(3)==bad) &&
                           action[k]==(history.back(3)==good ? plus[k] : minus[k]));
                }
            }
            if (!old) assert(action[0]==action[1] && action[2]==action[3]);
            predicted[j]=action[0];
            checked[j]=true;
            const bool hidden=h[3]!=alt_h[3],sign=sgn(h[3])!=sgn(alt_h[3]);
            hidden_changes+=hidden;
            sign_changes+=sign;
            contrast_changes+=contrast;
            assert(action[0]==action[2] || contrast);
            int diff=0,lost=0;
            for (int k=1;k<4;++k) {
                if (action[0]!=action[k]) diff|=1<<(k-1);
                if (plus[0]!=minus[0] && plus[k]==minus[k]) lost|=1<<(k-1);
            }
            ++decisions[old][diff];
            if (plus[0]!=minus[0]) ++specific[old][lost];
            const bool now[]={hidden,sign,contrast,bool(diff&2),bool(lost&2)};
            const char* labels[]={"hidden","sign","contrast","choice","harvest"};
            for (int i=0;i<5;++i) if (now[i] && !found[i]) {
                found[i]=true;
                first<<labels[i]<<','<<z.w.ids()[j]<<','<<tick+1<<','<<history.age
                     <<','<<carry[j][0]<<','<<carry[j][1]<<',';
                for (int d=1;d<=std::min(history.age,6);++d)
                    first<<(d==1 ? "" : " ")<<history.back(d);
                for (const int* v:{h,alt_h}) {
                    first<<',';
                    for (int d=0;d<net.size();++d) first<<(d ? " " : "")<<v[d];
                }
                for (int x:action) first<<','<<x;
                for (int x:{good,bad,plus[0],minus[0],plus[2],minus[2]}) first<<','<<x;
                first<<'\n';
            }
        }
    }

    void after(Arena& z,std::uint64_t tick) {
        Spare::after(z,tick);
        if (tick<47545) return;
        for (int j=0;j<kCapacity;++j) if (checked[j]) assert(predicted[j]==gate::action[j]);
    }

    void finish(const std::string& path) {
        first.flush();
        std::ofstream out(path+".twin_patterns.csv"),totals(path+".twin_counts.csv");
        out<<"also_old,mask,changed_action,discrimination_lost\n";
        for (int i:{0,1}) for (int k=0;k<8;++k)
            out<<i<<','<<k<<','<<decisions[i][k]<<','<<specific[i][k]<<'\n';
        totals<<"hidden,sign,contrast,eligible_later_only,eligible_both\n"
              <<hidden_changes<<','<<sign_changes<<','<<contrast_changes
              <<','<<eligible_pairs[0]<<','<<eligible_pairs[1]<<'\n';
        out.flush(); totals.flush();
        assert(first && out && totals);
    }
};

void twin_trials(const Arena& z,Twin& w,const std::string& base) {
    w.finish(base);
    unsigned field;
    while (std::cin>>field) {
        const Habitat next(field,interleaved,2,limit,60);
        for (int mask:{0,1,2,4,8,14,15}) {
            auto sub=std::make_unique<Spare>(w);
            long removed=0,agents=0;
            for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
                const int before=removed;
                for (int a:{0,1}) {
                    auto& marks=sub->family[j].side[a];
                    marks.reset();
                    for (int i=0;i<4;++i)
                        if (mask & w.carry[j][a] & (1<<i)) marks.set(Twin::loci[i]);
                    removed+=marks.count();
                }
                agents+=removed>before;
            }
            std::cout<<field<<','<<mask<<','<<removed<<','<<agents;
            trial(z,*sub,next,2,base+"."+std::to_string(field)+"."+std::to_string(mask),removed);
            std::cout<<'\n'<<std::flush;
        }
    }
}
