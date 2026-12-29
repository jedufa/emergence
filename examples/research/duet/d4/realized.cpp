// A passive observer of ordinary mutation-frozen challenges, restored from stage three.
#include "observe.hpp"
#define main archived_world_main
#include "world.cpp"
#undef main

namespace {
bool carrier(const Arena& z,int j) {
    const auto& net=z.net[j];
    if (net.size()<2) return false;
    const auto& a=net.units[0];
    const auto& b=net.units[1];
    return !a.self && !b.self && b.sense && a.sense*z.genes[j].edge(1,0,false)==-b.sense
           && (b.out[5]-b.out[0])*b.sense>0;
}

struct Matings : Census {
    using Word=std::uint32_t;
    Word old[kCapacity]{},deaths[kCapacity]{},births[kCapacity/2][5]{};
    bool directional[kCapacity]{};
    Word n{};
    std::ofstream tape;
    explicit Matings(const std::string& root):Census(root+"unused"),tape(root+"events",std::ios::binary) {
        static_assert(std::endian::native==std::endian::little);
        prefix.close();
        assert(tape);
    }
    void charge(Arena& z,uint2 key,int* scores) {
        Census::charge(z,key,scores);
        n=0;
        for (int j=0;j<kCapacity;++j) old[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Census::birth(z,j,e,key);
        assert(frozen && !pool && n<kCapacity/2 && e.agent_id==z.w.ids()[j]
               && e.agent_id<UINT32_MAX && e.parent_a_id!=e.parent_b_id);
        auto& row=births[n++];
        row[0]=e.agent_id;
        row[1]=e.parent_a_id;
        row[2]=e.parent_b_id;
        row[3]=counter_rng32(key,0x71cf02u,e.agent_id,0,0)&3;
        row[4]=directional[j]=carrier(z,j);
        for (int side:{0,1}) {
            const int parent=z.by_id.at(row[1+side]);
            assert(old[parent]==row[1+side]);
            const auto& donor=z.genes[parent].copy[(row[3]>>side)&1u];
            const auto& child=z.genes[j].copy[side];
            assert(donor.size==child.size && donor.bases==child.bases);
        }
    }
    void after(Arena& z,std::uint64_t t) {
        Census::after(z,t);
        Word count=0,current=0;
        for (int j=0;j<kCapacity;++j) {
            if (old[j] && (!z.w.alive(j) || old[j]!=z.w.ids()[j])) deaths[count++]=old[j];
            if (z.w.alive(j)) current+=directional[j];
        }
        Word head[]{Word(t+1-blocks*span),Word(z.live()),current,n,count};
        bytes(tape,head,5);
        bytes(tape,births,n);
        bytes(tape,deaths,count);
    }
};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const auto root=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto& z=*model;
    initialize(z,seed,true);
    auto meter=std::make_unique<Matings>(root);
    auto& w=*meter;
    Budget b;
    snapshot_d4(stdin,true,seed,3,z,w,b,3,8);
    assert(b.completed==blocks && b.ticks==blocks*span && z.live());
    keep_state(z,root+"entry");
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) assert(!carrier(z,j));
    w.pool=false;
    w.frozen=true;
    w.q={};
    const auto mutation=z.w.header()[kMutationCount];
    Layout env(seed,true,true,8,false);
    const auto c=play(z,env,challenge,384,false,Test{},w);
    w.collect(c);
    assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
    b.normal_ticks=c.ticks;
    b.normal_decisions=c.decisions;
    b.normal_births=c.births;
    b.normal_paid=w.q.paid;
    w.tape.close();
    assert(w.tape);
    keep_state(z,root+"normal");
    auto* out=std::fopen((root+"state4").c_str(),"wbx");
    assert(out);
    snapshot_d4(out,false,seed,4,z,w,b,3,8);
    assert(!std::fclose(out));
    report(w,b,z.live());
    return std::cout.flush() ? 0 : 1;
}
