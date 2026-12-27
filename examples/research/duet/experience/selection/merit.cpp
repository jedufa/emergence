// Compare the actual circuit to four unexpressed copies on its own pedigree.
#include <algorithm>
#include "shadow.hpp"
namespace {
using namespace selection;
constexpr Config ranked{1023,0,0,1,1,2,7,1,1};

void start(State& z,bool donor) {
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        field<std::int16_t>(z.w.row,kEnergyOffset)[j]=30;
        if (donor) {
            for (int h:{0,1}) genes[policy_allele_index(h,5,j)]=64/8-16;
            express_genome(z.w.row,j);
        }
    }
}

struct CountsHere {
    int path{},gather{};
    void add(const Genes& g) {
        const auto d=differences(ranked,g);
        for (int i=0;i<2;++i) if (d[i]) {
            assert(!d[1-i]);
            ++path;
            gather+=ranked.weight(g.get(i))*(g.get(out+5*n+i)-g.get(out+i))>0;
        }
    }
};

void reassign(State& z,bool split) {
    auto before=std::make_unique<State>(z);
    std::vector<int> slots;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) slots.push_back(j);
    assert(slots.size()==256);
    const auto key=rng_tick_key(z.w.header(),0);
    // Identical permutation in both arms. Leave the first copy in place for split.
    auto other=slots;
    for (unsigned j=other.size()-1;j>0;--j) {
        auto bits=counter_rng32(key,0x71cfb0u,j,0,0);
        std::swap(other[j],other[high_product(bits,j+1)]);
    }
    for (unsigned j=0;j<slots.size();++j) {
        const auto& g=before->agents[other[j]].g;
        if (split) z.agents[slots[j]].g.copy[1]=g.copy[1];
        else z.agents[slots[j]].g=g;
    }
    for (int h:{0,1}) {
        std::vector<Copy> a,b;
        for (auto j:slots) {
            a.push_back(before->agents[j].g.copy[h]);
            b.push_back(z.agents[j].g.copy[h]);
        }
        std::sort(a.begin(),a.end());
        std::sort(b.begin(),b.end());
        assert(a==b);
    }
}
}
int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto src=std::make_unique<Observed>(seed,Env{1,1,1,96});
    start(*src,true);
    auto report=[&](State& z,Run& r,std::string name,bool train=false) {
        CountsHere v[1+copies];
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            v[0].add(z.agents[j].g);
            if (train) for (int i=0;i<copies;++i) v[i+1].add(src->silent[j][i]);
        }
        std::cout << seed << ',' << host << ',' << n << ',' << name;
        for (auto c:v) std::cout << ',' << c.path << ',' << c.gather;
        r.q.emit(z,true);
    };
    Run train(ranked);
    const WorldRisk land(seed,8),test(host,8);
    for (int k=1;k<=24;++k) {
        train.play(*src,land,2400,144,8,60);
        report(*src,train,"source"+std::to_string(k),true);
    }
    auto original=transplant(*src,host,entire);
    start(*original,false);
    auto host_test=[&](std::string name,int q=-1,Change op=normal,bool iid=false) {
        auto z=std::make_unique<State>(*original);
        if (q>=0) {
            auto alt=std::make_unique<State>(*src);
            for (int j=0;j<kCapacity;++j) if (alt->w.alive(j))
                alt->agents[j].g=src->silent[j][q];
            z=transplant(*alt,host,entire);
            start(*z,false);
        } else if (name=="mixed" || name=="split") reassign(*z,name=="split");
        assert(!std::memcmp(z->w.row,original->w.row,kStateBytes));
        const WorldRisk fresh(host,1);
        Run r(ranked);
        for (int ticks:{1800,5400}) {
            if (src->live()) r.play(*z,iid ? fresh : test,ticks,384,8,60,op);
            report(src->live() ? *z : static_cast<State&>(*src),r,
                   name+(ticks==1800 ? "_start" : ""));
        }
    };
    host_test("ongoing");
    for (int q=0;q<copies;++q) host_test("s"+std::to_string(q),q);
    host_test("mixed");
    host_test("split");
    host_test("food",-1,without_food);
    host_test("other",-1,except_food);
    host_test("iid",-1,normal,true);
    host_test("iidfood",-1,without_food,true);
    host_test("iidother",-1,except_food,true);
    return std::cout.flush() ? 0 : 1;
}
