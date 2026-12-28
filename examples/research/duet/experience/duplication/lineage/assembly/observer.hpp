// Included in a disposable copy of the archived discovery driver.
struct Assembly : Spare {
    std::ofstream births, events, alive;
    bool inherited31[kCapacity][2]{};
    Circuit edited[kCapacity];
    int expect[kCapacity]{};
    bool checked[kCapacity]{};

    struct Flags {
        bool first[7]{};
    };
    Flags counts[kCapacity]{};
    std::uint64_t child[kCapacity]{};
    int marked[kCapacity]{};
    long total{},aged{},harvest_eligible{},positive{},negative{};
    long effects[7]{};
    std::ofstream census;

    explicit Assembly(const std::string& path): Spare(path),
        births(path+".births.csv"), events(path+".events.csv"), alive(path+".alive.csv"),census(path+".census.csv") {
        assert(births && events && alive && census);
        births<<"agent,tick,p0,d0,p1,d1,marked,pre0,pre1,point0,point1,width0,width1,final0,final1\n";
        events<<"agent,decision,age,first_hidden,first_sign,first_contrast,first_choice,"
                "first_C,first_C_specific,first_harvest_specific,live_h,edited_h,history,"
                "factual,other,live_scores,edited_scores,replace_live,replace_edited,"
                "prior_if_good,prior_if_bad,good_live,bad_live,good_edited,bad_edited\n";
        alive<<"agent,slot,marked\n";
    }

    static void strand(std::ostream& out,const Strand& s) {
        out<<',';
        for (auto v:s.bases) out<<char('3'+v); // 0..6 encode -3..3, '' denotes zero rows
    }

    static void values(std::ostream& out,const int* v,int n) {
        out<<',';
        for (int i=0;i<n;++i) {
            if (i) out<<' ';
            out<<v[i];
        }
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        // Trace the stages in arrive() before Spare adds the silent copy.
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const auto& g=z.genes[j];
        const std::uint64_t uid[]={e.parent_a_id,e.parent_b_id};
        Pair pre,point;
        bool carry[2]{};
        for (int a:{0,1}) {
            const int p=z.by_id.at(uid[a]),which=int((bits>>a)&1u);
            assert(p!=j && z.w.ids()[p]==uid[a]);
            pre.copy[a]=z.genes[p].copy[which];
            point.copy[a]=pre.copy[a];
            point.copy[a].mutate(key,e.agent_id,a,z.rule.point);
            Strand resized=point.copy[a];
            const auto v=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
            const int n=move_size(resized.size,z.rule,v.x);
            if (n!=resized.size) resized.edit(n);
            assert(g.copy[a].size==n && g.copy[a].bases==resized.bases);
            carry[a]=inherited31[p][which] && g.copy[a].read(31)==-1;
        }
        auto before=g;
        Spare::birth(z,j,e,key);
        if (e.agent_id==114612) {
            assert(tick==39025 && !carry[0] && !carry[1] && !before.copy[1].read(31));
            assert(family[j].twin==1 && g.copy[1].read(31)==-1);
            carry[1]=true;
        }
        child[j]=e.agent_id;
        counts[j]={};
        marked[j]=int(carry[0])+2*int(carry[1]);
        for (int a:{0,1}) {
            inherited31[j][a]=carry[a];
            if (carry[a]) assert(family[j].side[a][31] && g.copy[a].read(31)==-1);
        }
        if (marked[j]) {
            Pair alt=g;
            for (int a:{0,1}) if (carry[a]) alt.copy[a].bases[31]=0;
            edited[j].express(alt,false);
        }
        births<<e.agent_id<<','<<tick<<','<<uid[0]<<','<<(bits&1u)<<','<<uid[1]<<','
              <<((bits>>1)&1u)<<','<<marked[j];
        for (const Pair* pair:{&pre,&point,&before}) for (const auto& s:pair->copy) strand(births,s);
        for (const auto& s:g.copy) strand(births,s);
        births<<'\n';
    }

    void charge(Arena& z,uint2 key,int* scores) {
        Spare::charge(z,key,scores);
        auto tick=z.w.header()[kNextAbsoluteTick];
        if (tick<39025) return;
        alignas(64) std::uint8_t sites[kStateBytes];
        bool prepared=false;
        for (int j=0;j<kCapacity;++j) {
            checked[j]=false;
            if (!z.w.alive(j) || !marked[j]) continue;
            assert(z.w.ids()[j]==child[j]);
            auto& flag=counts[j];
            ++total;
            const auto& net=z.net[j];
            const auto& history=z.record[j];
            int h[128],alt[128],before[kActions],after[kActions],score[kActions];
            history.replay(net,limit,h,128);
            assert(std::equal(net.h.begin(),net.h.end(),h));
            history.replay(edited[j],limit,alt,128);
            net.scores(h,z.env.gain,before);
            edited[j].scores(alt,z.env.gain,after);
            auto* real=scores+kActions*j;
            bool contrast=false;
            for (int k=0;k<kActions;++k) {
                contrast|=before[k]-before[0]!=after[k]-after[0];
                score[k]=real[k]+after[k]-before[k];
            }
            if (!prepared) {
                std::memcpy(sites,z.w.row,kStateBytes);
                for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
                prepared=true;
            }
            const int factual=controller_action(sites,j,memory::mask,key,0,real);
            const int other=controller_action(sites,j,memory::mask,key,0,score);
            checked[j]=true;
            expect[j]=factual;
            const bool hidden=h[2]!=alt[2],sign=sgn(h[2])!=sgn(alt[2]),choice=factual!=other;
            assert(!choice || contrast);
            // Match the native world and energy fee while varying only the
            // third sensor value. Probe a paired harvest when the original
            // observer's same-site and balance-accounting conditions hold.
            auto at=[&](const Circuit& c,int x) {
                int v[128],a[kActions];
                history.replay(c,limit,v,128,3,x);
                c.scores(v,z.env.gain,a);
                for (int k=0;k<kActions;++k) a[k]+=real[k]-before[k];
                return controller_action(sites,j,memory::mask,key,0,a);
            };
            int replace=factual,replace_alt=other;
            int good=-1,bad=-1,live_g=-1,live_b=-1,edit_g=-1,edit_b=-1;
            if (history.age>=3) {
                ++aged;
                replace=at(net,history.back(2));
                replace_alt=at(edited[j],history.back(2));
                int pos=(history.age-2)%2;
                int debit=1+history.fees[pos],amount=history.amounts[pos],B=history.back(2);
                if (history.sites[pos]==int(z.w.positions()[j]) && std::abs(amount)>debit &&
                    history.back(3)+amount-debit==B && B+debit-std::abs(amount)>=1 &&
                    B+debit+std::abs(amount)<=limit) {
                    ++harvest_eligible;
                    good=B+debit-std::abs(amount);
                    bad=B+debit+std::abs(amount);
                    live_g=at(net,good); live_b=at(net,bad);
                    edit_g=at(edited[j],good); edit_b=at(edited[j],bad);
                    assert((amount>0 ? live_g : live_b)==factual && (amount>0 ? edit_g : edit_b)==other);
                    if (live_g!=live_b && edit_g==edit_b) {
                        positive+=live_g==5;
                        negative+=live_b==5;
                    }
                }
            }
            bool now[]={hidden,sign,contrast,choice,factual!=replace,
                factual!=replace && other==replace_alt,live_g!=live_b && edit_g==edit_b};
            bool report=false;
            for (int i=0;i<7;++i) {
                effects[i]+=now[i];
                now[i]=now[i] && !flag.first[i];
                flag.first[i]|=now[i];
                report|=now[i];
            }
            if (!report) continue;
            events<<child[j]<<','<<tick+1<<','<<history.age;
            for (bool change:now) events<<','<<change;
            values(events,h,net.size());
            values(events,alt,net.size());
            int readings[6];
            for (int i=0;i<std::min(6,history.age);++i) readings[i]=history.back(i+1);
            values(events,readings,std::min(6,history.age));
            events<<','<<factual<<','<<other;
            values(events,before,kActions);
            values(events,after,kActions);
            for (int x:{replace,replace_alt,good,bad,live_g,live_b,edit_g,edit_b}) events<<','<<x;
            events<<'\n';
        }
    }
    void after(Arena& z,std::uint64_t tick) {
        Spare::after(z,tick);
        if (tick<39025) return;
        for (int j=0;j<kCapacity;++j) if (checked[j]) assert(expect[j]==gate::action[j]);
        if (tick+1==57600) {
            for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
                alive<<z.w.ids()[j]<<','<<j<<','<<marked[j]<<'\n';
            }
            census<<"decisions,age3,eligible,good_only_gather,bad_only_gather,hidden,sign,contrast,"
                    "choice,replace_C,replace_C_specific,harvest_specific\n";
            census<<total<<','<<aged<<','<<harvest_eligible<<','<<positive<<','<<negative;
            for (auto v:effects) census<<','<<v;
            census<<'\n';
            births.flush(); events.flush(); alive.flush(); census.flush();
            assert(births && events && alive && census);
        }
    }
};
