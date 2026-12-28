// Pre-restoration measurements at fixed times while a branch is actually running.
struct Meter : Pulse {
    using Pulse::Pulse;
    std::array<std::array<long,7>,5> frames{};
    void after(Arena& z,std::uint64_t tick) {
        Pulse::after(z,tick);
        const int t=static_cast<int>(tick+1)-57600;
        if(t<256 || t>512 || t%64) return;
        auto& m=frames[(t-256)/64];
        const auto* row=z.w.row;
        const auto* e=field<std::int16_t>(row,kEnergyOffset);
        const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
        const auto* pos=field<std::uint16_t>(row,kPositionOffset);
        const auto* occupied=field<std::uint16_t>(row,kOccupancyOffset);
        auto type=[&](int i){return traits[expressed_trait_index(0,i)]<0;};
        int a=0;
        for(int j=0;j<kCapacity;++j) if(z.w.alive(j)){
            ++m[0]; m[1]+=e[j]; m[2]+=e[j]>=60; a+=type(j);
            for(int d=1;d<=4;++d) {
                int k=occupied[movement_target(pos[j],d)];
                if(k==kEmpty || k<=j || type(j)==type(k)) continue;
                assert(z.w.alive(k));
                ++m[3]; m[4]+=e[j]>=60 && e[k]>=60;
            }
        }
        m[5]=std::min<long>(a,m[0]-a);
        m[6]=z.w.header()[kBirthCount];
        assert(m[0]==z.live());
    }
    void emit() const {
        for(auto& row:frames){
            std::cout<<"SNAP";
            for(auto x:row) std::cout<<','<<x;
            std::cout<<'\n';
        }
        Pulse::emit();
    }
};
