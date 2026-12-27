// Decode every altered coefficient at the first differing choice on an adjacent pair.
#define LINKAGE_PIVOT_NO_MAIN
#include "../find.cpp"
#undef LINKAGE_PIVOT_NO_MAIN

namespace {
static_assert(kActions==7 && !(memory::mask & kRandomTies));

// Read the integer native score relative to action zero through comparisons.
// Suppress unrelated actions. At equality the lower index wins.
int contrast(const std::uint8_t* row,int j,uint2 key,int k) {
    auto winner=[&](int extra) {
        int scores[kActions];
        std::fill_n(scores,kActions,-(1<<24));
        scores[0]=extra;
        scores[k]=0;
        const int chosen=controller_action(row,j,memory::mask,key,0,scores);
        assert(chosen==0 || chosen==k);
        return chosen;
    };
    int low=-(1<<20),high=1<<20;
    assert(winner(low)==k && winner(high)==0);
    while (high-low>1) {
        const int mid=low+(high-low)/2;
        if (winner(mid)) low=mid;
        else high=mid;
    }
    return high;
}

std::string outcomes(const Arena& lo,const Arena& hi,int j,int focal,
                     const std::uint8_t* shadow,uint2 key,int low,int high) {
    const auto& a=lo.genes[j];
    const auto& b=hi.genes[j];
    if (a.size()!=b.size() || a.size()<=focal) return "-";
    for (int side:{0,1}) {
        if (a.copy[side].size!=b.copy[side].size) return "-";
        for (int k=0;k<length(a.copy[side].size);++k)
            if ((k<length(focal) || k>=length(focal+1)) &&
                a.copy[side].read(k)!=b.copy[side].read(k)) return "-";
    }
    std::vector<int> positions;
    const auto choose=[&](int k,bool signed_weight) {
        if (signed_weight ? sgn(a.get(k))!=sgn(b.get(k)) : a.get(k)!=b.get(k))
            positions.push_back(k);
    };
    choose(input(focal),true);
    for (int k=0;k<kActions;++k) choose(motor(focal,k),false);
    for (int i=0;i<focal;++i) choose(link(focal,i),true);
    assert(!positions.empty() && positions.size()<=13);
    const auto& h=lo.record[j];
    assert(h.age==hi.record[j].age);
    for (int k=1;k<=std::min(h.age,6);++k) assert(h.back(k)==hi.record[j].back(k));
    std::string result;
    const unsigned count=1u<<positions.size();
    for (unsigned mask=0;mask<count;++mask) {
        Pair mix=a;
        for (int side:{0,1}) for (unsigned k=0;k<positions.size();++k) {
            if (!(mask>>k&1u)) continue;
            const int pos=positions[k];
            if (pos<length(mix.copy[side].size))
                mix.copy[side].bases[pos]=b.copy[side].bases[pos];
        }
        Circuit net;
        net.express(mix,false);
        int hidden[6],score[kActions];
        h.replay(net,limit,hidden,6);
        net.scores(hidden,lo.env.gain,score);
        const int action=controller_action(shadow,j,memory::mask,key,0,score);
        result.push_back('0'+action);
        if (!mask || mask==count-1) {
            const auto& factual=(!mask ? lo : hi).net[j];
            assert(action==(!mask ? low : high) && same(net,factual) &&
                   std::equal(factual.h.begin(),factual.h.end(),hidden));
        }
    }
    return result;
}

void inspect_choice(const Arena& start,const Habitat& habitat,long high,long birth,
                    long decision,std::FILE* out) {
    auto lo=std::make_unique<Arena>(start),hi=std::make_unique<Arena>(start);
    Prefix a(high-1,high),b(high,high);
    for (auto p:{std::pair{lo.get(),&a},std::pair{hi.get(),&b}}) {
        play(*p.first,habitat,int(birth-57600),384,false,Test{},*p.second);
        assert(p.second->event.step==birth && p.second->snapshot);
        boundary(*p.first,out,out);
    }
    assert(a.event.row==b.event.row && a.event.child==b.event.child);
    ActionTape left(habitat,*lo),right(habitat,*hi);
    for (long tick=birth;tick<decision;++tick) {
        assert(lo->live() && !std::memcmp(lo->w.row,hi->w.row,kStateBytes));
        if (tick+1==decision) break;
        play(*lo,habitat,1,384,false,Test{},left);
        play(*hi,habitat,1,384,false,Test{},right);
        for (int j=0;j<kCapacity;++j) assert(left.decisions[j]==right.decisions[j]);
    }
    const auto tick=lo->w.header()[kNextAbsoluteTick];
    assert(tick==std::uint64_t(decision-1));
    boundary(*lo,out,out);
    boundary(*hi,out,out);
    auto observed_lo=std::make_unique<Arena>(*lo),observed_hi=std::make_unique<Arena>(*hi);
    play(*observed_lo,habitat,1,384,false,Test{},left);
    play(*observed_hi,habitat,1,384,false,Test{},right);

    // Reconstruct the same uncharged native view used in the ordinary decision audit.
    alignas(64) std::uint8_t shadow[kStateBytes];
    std::memcpy(shadow,lo->w.row,kStateBytes);
    const auto key=rng_tick_key(lo->w.header(),tick);
    ecology::diffuse(field<std::uint16_t>(shadow,kWasteOffset),4);
    for (int i=0;i<kSites;++i) (void)update_site(shadow,i,tick,key,memory::mask,nullptr,false);
    int count=0;
    for (int j=0;j<kCapacity;++j) {
        const int x=left.decisions[j],y=right.decisions[j];
        if (x==y) continue;
        ++count;
        assert(left.agents[j] && left.agents[j]==right.agents[j]);
        const auto all=outcomes(*lo,*hi,j,a.event.row,shadow,key,x,y);
        std::cout<<tick+1<<','<<left.agents[j]<<','<<left.sites[j]<<','<<left.balances[j]
                 <<','<<x<<','<<y<<','<<j<<','<<lo->env.gain<<",0";
        for (int k=1;k<kActions;++k) std::cout<<','<<contrast(shadow,j,key,k);
        std::cout<<','<<all<<'\n';
    }
    assert(count);
}
}

int main(int argc,char** argv) {
    unsigned seed,field_key;
    long high,birth,decision;
    if (argc!=3 || !(std::cin>>seed>>field_key>>high>>birth>>decision) ||
        !(high>0 && 57600<birth && birth<decision && decision<=72000)) return 2;
    const auto z=restore(seed,argv[1]);
    auto* out=std::fopen(argv[2],"wbx");
    if (!out) return 3;
    inspect_choice(*z,Habitat(field_key,interleaved,2,limit,60),high,birth,decision,out);
    return (!std::fclose(out) && std::cout.flush()) ? 0 : 4;
}
