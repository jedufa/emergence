#pragma once
// Both observers are read-only and optional. Changes to inputs remain on private copies.
namespace {
struct ChoiceTable {
    long n[4]{};
    void add(bool plus,bool minus) { ++n[2*int(plus)+int(minus)]; }
    void emit(std::ostream& out,long tick,int parity,int change) const {
        out<<tick<<','<<parity<<','<<change<<','<<n[2]<<','<<n[1]<<','<<n[3]<<','<<n[0]<<'\n';
    }
};

struct Context {
    ChoiceTable live[2]{};
    int assay_constant=1;
    bool watch=false;

    void value(const Arena& src,int j,const std::uint8_t* row,uint2 key,int,bool) {
        if (!watch) return;
        const auto& net=src.net[j];
        const auto& h=src.record[j];
        if (h.age<3) return;
        const int idx=(h.age-2)%2,amount=h.amounts[idx],end=h.back(2);
        assert(!h.fees[idx]);
        if (h.sites[idx]!=field<std::uint16_t>(row,kPositionOffset)[j] || abs(amount)<=1 ||
            h.back(3)+amount-1!=end || end+1-abs(amount)<1 || end+1+abs(amount)>limit) return;
        auto gather=[&](int sign) {
            int v[128],score[kActions];
            h.replay(net,limit,v,128,3,end+1-sign*abs(amount));
            net.scores(v,src.env.gain,score);
            adjust_constant(row,j,assay_constant,score);
            return controller_action(row,j,memory::mask,key,0,score)==5;
        };
        live[h.back(1)==h.back(2)].add(gather(1),gather(-1));
    }

    void assay(const Arena& src,std::ostream& out,long tick) const {
        for (int flat:{0,1}) live[flat].emit(out,tick,-1,flat);
        auto site=create(1050000013u,forager,true,true,Rule{0,6,24,24,8,false,false,0});
        auto* row=site->w.row;
        auto first=rng_tick_key(site->w.header(),0);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,0,first,memory::mask,nullptr,false);
        const auto* evolved=field<std::int32_t>(src.w.row,kExpressedPolicyOffset);
        auto* target=field<std::int32_t>(row,kExpressedPolicyOffset);
        ChoiceTable tab[2][3]{};
        const int changes[]={5,-7,0};
        for (int j=0;j<kCapacity;++j) if (src.w.alive(j)) {
            Circuit net;
            net.express(src.genes[j],false);
            for (int e:{24,40,56,72,88,104}) {
                int scores[3][2][kActions];
                for (int k=0;k<3;++k) for (int better:{0,1}) {
                    const int mid=e-changes[k],early=mid+(better ? -5 : 7);
                    std::fill(net.h.begin(),net.h.end(),0);
                    for (int i=0;i<4;++i) net.step(early,limit);
                    net.step(mid,limit);
                    net.step(e,limit);
                    net.scores(net.h.data(),src.env.gain,scores[k][better]);
                    adjust_constant(src.w.row,j,assay_constant,scores[k][better]);
                }
                for (int slot=0;slot<=119;slot+=17) {
                    field<std::int16_t>(row,kEnergyOffset)[slot]=std::int16_t(e);
                    for (int a=0;a<kActions;++a) for (int k=0;k<4;++k)
                        target[expressed_policy_index(a,k,slot)]=evolved[expressed_policy_index(a,k,j)];
                    for (int p:{0,1}) {
                        site->w.header()[kNextAbsoluteTick]=p;
                        const auto key=rng_tick_key(site->w.header(),p);
                        for (int k=0;k<3;++k) {
                            auto gather=[&](int choice) {
                                return controller_action(row,slot,memory::mask,key,0,scores[k][choice])==5;
                            };
                            bool plus=gather(1),minus=gather(0);
                            assert(net.size()>=3 || plus==minus);
                            tab[p][k].add(plus,minus);
                        }
                    }
                }
            }
        }
        for (int p:{0,1}) for (int k=0;k<3;++k) tab[p][k].emit(out,tick,p,changes[k]);
    }
};
}
