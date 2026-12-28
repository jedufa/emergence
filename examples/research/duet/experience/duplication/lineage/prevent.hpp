// Included in a disposable copy of the archived driver after spare.hpp.
// Only runs on the one selected original founder with copy mode.
struct Prevent : Spare {
    explicit Prevent(const std::string& path):Spare(path),tape(path+".actions",std::ios::binary),path(path) {
        assert(tape);
    }
    int arm=0; // 0 factual, 1 prevent, 2 clear/restore sham
    int hits=0;
    std::ofstream tape;
    std::string path;
    struct Ancestor { std::uint64_t agent,tick; int side,parent; };
    std::vector<Ancestor> ancestry{{}};
    int node[kCapacity][2]{};
    bool witness=false;
    void record_witness(Arena& z,int* score) {
        const int j=21;
        assert(z.w.alive(j) && z.w.ids()[j]==127625);
        auto state=std::fopen((path+".witness.native").c_str(),"wbx");
        assert(state);
        put(state,z.w.row,kStateBytes);
        assert(!std::fclose(state));
        std::ofstream info(path+".witness.csv");
        assert(info);
        info<<"field,index,values\n";
        const auto& g=z.genes[j];
        const auto& net=z.net[j];
        const auto& rec=z.record[j];
        for (int a:{0,1}) {
            info<<"strand,"<<a<<",";
            for (int k=0;k<int(g.copy[a].bases.size());++k) {
                if (k) info<<' ';
                info<<g.copy[a].read(k);
            }
            info<<'\n';
            info<<"lineage,"<<a<<",";
            for (int n=node[j][a];n;n=ancestry[n].parent) {
                const auto& v=ancestry[n];
                info<<v.agent<<':'<<v.tick<<':'<<v.side<<' ';
            }
            info<<'\n';
        }
        auto write=[&](const char* name,const int* a,int n) {
            info<<name<<",0,";
            for (int k=0;k<n;++k) { if (k) info<<' '; info<<a[k]; }
            info<<'\n';
        };
        int hist[6],raw[kActions];
        for (int k=1;k<=std::min(rec.age,6);++k) hist[k-1]=rec.back(k);
        write("history",hist,std::min(rec.age,6));
        write("hidden",net.h.data(),net.size());
        net.scores(net.h.data(),z.env.gain,raw);
        write("memory_scores",raw,kActions);
        write("pre_fee_adjustments",score+j*kActions,kActions);
        assert(info);
        witness=true;
    }
    std::uint64_t occupants[kCapacity]{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        if (!frozen) {
            const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
            for (int a:{0,1}) {
                const auto p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
                const auto which=(bits>>a)&1u;
                const int prev=node[p][which];
                node[j][a]=0;
                if (prev && family[j].side[a][link(2,0)]) {
                    assert(z.genes[j].copy[a].read(link(2,0))==-1 &&
                           z.genes[p].copy[which].read(link(2,0))==-1);
                    node[j][a]=int(ancestry.size());
                    ancestry.push_back({e.agent_id,z.w.header()[kNextAbsoluteTick],a,prev});
                }
            }
        }
        if (e.agent_id!=114612 || frozen) return;
        assert(z.w.header()[kNextAbsoluteTick]==39025 && mode==1 && !hits);
        ++hits;
        constexpr int site=link(2,0);
        auto& g=z.genes[j];
        auto& s=g.copy[1];
        assert(site==31 && s.size==3 && family[j].side[1][site] && s.read(site)==-1);
        assert(family[j].twin==1 && g.copy[0].size<=2);
        if (arm!=1) {
            node[j][1]=int(ancestry.size());
            ancestry.push_back({e.agent_id,z.w.header()[kNextAbsoluteTick],1,0});
        }
        if (arm==0) return;
        s.bases[site]=0;
        family[j].side[1].reset(site);
        family[j].twin=-1;
        z.net[j].express(g,false);
        if (arm==2) {
            s.bases[site]=-1;
            family[j].side[1].set(site);
            family[j].twin=1;
            z.net[j].express(g,false);
        }
        // No other changes, no added/deleted rows, no perturbation to RNG.
    }
    void charge(Arena& z,uint2 key,int* scores) {
        if (z.w.header()[kNextAbsoluteTick]>=39025) {
            for (int j=0;j<kCapacity;++j) occupants[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
        }
        if (z.w.header()[kNextAbsoluteTick]==43402) record_witness(z,scores);
        Spare::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        Spare::after(z,tick);
        if (tick==43402) {
            assert(witness);
            std::ofstream info(path+".witness.csv",std::ios::app);
            info<<"actual_action,0,"<<gate::action[21]<<'\n';
            assert(info);
        }
        if (tick<39025) return;
        // Exact per-slot occupant and executed action, including empty slots.
        // Each record has fixed layout: uint64 tick, 512 uint64 IDs, 512 bytes.
        std::uint8_t action[kCapacity];
        for (int j=0;j<kCapacity;++j) action[j]=occupants[j] ? std::uint8_t(gate::action[j]) : 255;
        tape.write(reinterpret_cast<const char*>(&tick),sizeof(tick));
        tape.write(reinterpret_cast<const char*>(occupants),sizeof(occupants));
        tape.write(reinterpret_cast<const char*>(action),sizeof(action));
        assert(tape);
    }
};
