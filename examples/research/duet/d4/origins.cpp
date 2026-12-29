// Birth observer on unmodified W32 development. All event records stay private.
#define D4_CONTRAST_ONLY
#include "comparator.cpp"

namespace {
struct Origin : Census {
    using Census::Census;
    using Word=std::uint32_t;
    struct Birth {
        Word id,a,b;
        std::int8_t side,first,second,before,after,twin,width[2],strand[2][22];
    };
    static_assert(sizeof(Birth)==64 && std::endian::native==std::endian::little);
    Word old[kCapacity]{},deaths[kCapacity]{};
    int kinds[kCapacity]{},n{};
    Birth births[kCapacity/2]{};

    void charge(Arena& z,uint2 key,int* scores) {
        Census::charge(z,key,scores);
        n=0;
        for (int j=0;j<kCapacity;++j) old[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        assert(n<kCapacity/2 && e.agent_id<UINT32_MAX && e.agent_id==z.w.ids()[j]);
        auto& x=births[n++];
        x.id=e.agent_id;
        x.a=e.parent_a_id;
        x.b=e.parent_b_id;
        const int a=z.by_id.at(x.a),b=z.by_id.at(x.b);
        assert(old[a]==x.a && old[b]==x.b && a!=b);
        x.first=kind(z,a);
        x.second=kind(z,b);
        x.side=counter_rng32(key,0x71cf02u,x.id,0,0)&3;
        x.before=kind(z,j);
        Census::birth(z,j,e,key);
        x.after=kinds[j]=kind(z,j);
        x.twin=family[j].twin;
        for (int h:{0,1}) {
            const auto& g=z.genes[j].copy[h];
            x.width[h]=g.size;
            for (int k=0;k<22;++k) x.strand[h][k]=g.read(k);
        }
    }
    void after(Arena& z,std::uint64_t t) {
        Census::after(z,t);
        Word count=0,nonempty=0,sub=0,carriers=0;
        for (int j=0;j<kCapacity;++j) {
            if (old[j] && (!z.w.alive(j) || old[j]!=z.w.ids()[j])) deaths[count++]=old[j];
            if (z.w.alive(j)) {
                nonempty+=z.net[j].size()>0;
                sub+=kinds[j]>0;
                carriers+=kinds[j]==2;
            }
        }
        Word head[]{Word(t+1),Word(z.live()),nonempty,sub,carriers,Word(n),count};
        bytes(std::cout,head,7);
        bytes(std::cout,births,n);
        bytes(std::cout,deaths,count);
    }
    template<class T>
    static void bytes(std::ostream& out,const T* data,int n) {
        out.write(reinterpret_cast<const char*>(data),sizeof(T)*n);
    }
};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    std::ios::sync_with_stdio(false);
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const auto root=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Origin>(root+"prefix");
    for (int j=0;j<kCapacity;++j) if (model->w.alive(j)) {
        assert(!model->net[j].size() && model->w.ids()[j]==std::uint64_t(j+1));
    }
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,true,true);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,root+"entry");
    return std::cout.flush() ? 0 : 1;
}
