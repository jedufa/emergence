#pragma once
// Assay born controllers on common sites, never the active trajectory.
namespace {
void response(const Arena& src,int constant,std::ostream& out) {
    auto site=create(1050000013u,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    auto* row=site->w.row;
    auto first=rng_tick_key(site->w.header(),0);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int i=0;i<kSites;++i) (void)update_site(row,i,0,first,memory::mask,nullptr,false);
    const auto* evolved=field<std::int32_t>(src.w.row,kExpressedPolicyOffset);
    auto* target=field<std::int32_t>(row,kExpressedPolicyOffset);
    int tally[2][4]{};
    int count=0;
    for (int j=0;j<kCapacity;++j) if (src.w.alive(j)) {
        ++count;
        Circuit net;
        net.express(src.genes[j],false);
        for (int e:{24,40,56,72,88,104}) {
            int score[4][kActions];
            for (int g=0;g<4;++g) {
                const int early=g&2 ? -6 : 6, recent=g&1 ? -6 : 6;
                std::fill(net.h.begin(),net.h.end(),0);
                for (int i=0;i<4;++i) net.step(e+2-early-recent,limit);
                net.step(e+1-recent,limit);
                net.step(e,limit);
                net.scores(net.h.data(),src.env.gain,score[g]);
                adjust_constant(src.w.row,j,constant,score[g]);
            }
            for (int slot=0;slot<=119;slot+=17) {
                field<std::int16_t>(row,kEnergyOffset)[slot]=std::int16_t(e);
                for (int a=0;a<kActions;++a) for (int k=0;k<4;++k)
                    target[expressed_policy_index(a,k,slot)]=evolved[expressed_policy_index(a,k,j)];
                for (int parity:{0,1}) {
                    site->w.header()[kNextAbsoluteTick]=parity;
                    const auto key=rng_tick_key(site->w.header(),parity);
                    bool gathers[4];
                    for (int g=0;g<4;++g) {
                        gathers[g]=controller_action(row,slot,memory::mask,key,0,score[g])==5;
                        tally[parity][g]+=gathers[g];
                    }
                    if (net.size()<3) assert(gathers[0]==gathers[2] && gathers[1]==gathers[3]);
                    if (net.size()<2) assert(gathers[0]==gathers[1]);
                }
            }
        }
    }
    for (int p:{0,1}) {
        out<<field<std::uint64_t>(src.w.row,kHeaderOffset)[kNextAbsoluteTick]
           <<','<<p<<','<<count<<','<<count*48;
        for (int n:tally[p]) out<<','<<n;
        out<<'\n';
    }
}
}
