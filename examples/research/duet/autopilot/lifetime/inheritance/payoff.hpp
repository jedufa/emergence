// Temporary Pedigree extension. Fork the real pre-choice world for one tick.
struct Alternative {
    std::uint64_t rival{};
    int age{},actual[7]{},other[7]{};
};
std::map<std::uint64_t,Alternative> probes;
std::ofstream pay;
std::unique_ptr<Arena> control;
int explained{};

void read_cases(const std::string& base) {
    pay.open(base+".payoffs");
    std::ifstream in(base+".alternatives");
    std::uint64_t uid;
    while (in>>uid) {
        auto& p=probes[uid];
        in>>p.age>>p.rival;
        for (auto& v:p.actual) in>>v;
        for (auto& v:p.other) in>>v;
        assert(in && selected.count(uid));
    }
    assert(in.eof() && probes.size()==11);
}

void forks(Arena& z,int* score,std::uint8_t* poison,int minimum) {
    if (!collect_scores) return;
    assert(!control && frozen);
    for (int j=0;j<kCapacity;++j) {
        auto it=probes.find(pending[j]);
        if (it==probes.end() || it->second.age!=z.record[j].age+1) continue;
        const auto& p=it->second;
        const auto stats=gate::stats;
        int original[kCapacity]{};
        for (int mode:{0,1}) {
            auto f=std::make_unique<Arena>(z);
            auto& w=f->w;
            int adj[kCapacity*kActions],actions[kCapacity]{},intake[kCapacity]{};
            std::copy_n(score,kCapacity*kActions,adj);
            if (mode) for (int k=0;k<7;++k) adj[7*j+k]+=p.other[k]-p.actual[k];
            std::fill_n(captures,kCapacity,0);
            advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
                w.events,kEventRowsPerTick,&w.count,1,memory::mask & ~kMutation,
                minimum,nullptr,poison,actions,adj,intake);
            assert(w.header()[kStatus]==0 && captures[j]==7);
            assert(std::equal(totals[j],totals[j]+7,mode ? p.other : p.actual));
            if (!mode) std::copy_n(actions,kCapacity,original);
            else for (int k=0;k<kCapacity;++k) if (z.w.alive(k))
                assert((actions[k]!=original[k])==(k==j));
            const bool alive=w.alive(j) && w.ids()[j]==pending[j];
            const int final_energy=alive ? field<std::int16_t>(w.row,kEnergyOffset)[j] : -32768;
            const int health=alive ? field<std::int16_t>(w.row,kHealthOffset)[j] : -32768;
            pay<<pending[j]<<' '<<p.age<<' '<<p.rival<<' '<<mode<<' '
               <<z.w.header()[kNextAbsoluteTick]<<' '<<actions[j]<<' '
               <<gate::before[j]<<' '<<gate::fee[j]<<' '<<intake[j]<<' '
               <<gate::ready[j]<<' '<<alive<<' '<<final_energy<<' '<<health<<' '
               <<w.header()[kBirthCount]-z.w.header()[kBirthCount]<<'\n';
            if (!mode) control=std::move(f);
            gate::stats=stats;
        }
        // The real native step rewrites every live slot's action and amount.
        std::fill_n(captures,kCapacity,0);
        ++explained;
    }
}

void confirm(const Arena& z) {
    if (!control) return;
    assert(!std::memcmp(control->w.row,z.w.row,kStateBytes));
    assert(control->w.count==z.w.count);
    control.reset();
}
