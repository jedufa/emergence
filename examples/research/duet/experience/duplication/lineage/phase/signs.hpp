// Retrospective classifications never feed back into the agent or the world.
namespace signs {
using Key=std::array<int,17>;  // 16 effective features and the complete hidden sign code

template<int choices> struct Majority {
    int bins[choices]{},largest{};
    // Increment in sample count minus the count of the most frequent label.
    int loss(int v) {
        assert(v>=0 && v<choices);
        if (++bins[v]>largest) { ++largest; return 0; }
        return 1;
    }
};
struct Vote {
    long tick{},action{-1},value{};
    readout::Vector h{};
    void emit() const {
        std::cout<<','<<tick<<','<<action<<','<<value;
        for (auto v:h) std::cout<<','<<v;
    }
};
struct Cell {
    Majority<3> labels{};
    Majority<kActions> actions{};
    Vote first{};
};
// Independent counting in the second build. Native feature 10 is a
// nondecreasing function of age, so once that byte advances no earlier
// input key can recur for the same owner. Keep the full exact key.
#ifdef DUET_AGE_BINS
struct Inputs {
    int age{-129};
    std::vector<std::pair<Key,Cell>> block;
    void clear() { age=-129; block.clear(); }
    Cell& operator[](const Key& key) {
        if (key[10]<age) std::abort();
        if (key[10]!=age) { block.clear(); age=key[10]; }
        for (auto& pair:block) if (pair.first==key) return pair.second;
        return block.emplace_back(key,Cell{}).second;
    }
};
#else
using Inputs=std::map<Key,Cell>;
#endif
struct Owner {
    std::uint64_t id{};
    std::map<int,Majority<3>> signs{};
    Inputs observed{};
};
struct Sample {
    std::uint64_t id{};
    int energy{};
    Vote vote{};
    readout::Vector weights{};
    long divisor{};
};
struct Compare : readout::Readout {
    explicit Compare(const Spare& parent,const Habitat& field,int a)
        :readout::Readout(parent,field,readout::linear),quantize(a) {}
    const int quantize;
    Owner owners[kCapacity]{};
    Sample samples[kCapacity]{};
    long disagreement{},audited{},sign_error{},input_error{},unique{},action_error{},witness{};

    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            auto& s=samples[j];
            s.id=0;
            if (!z.w.alive(j) || !target[j] || z.record[j].age<6 || decoder[j].degree<need) continue;
            const auto& net=z.net[j];
            const auto& r=decoder[j];
            const long raw=r.numerator(net,false);
            if (raw!=r.divisor*(z.record[j].back(period)-z.record[j].back(need))) std::abort();
            ++checks;
            long code=0;
            s.vote.h={};
            for (int k=0;k<net.size();++k) {
                s.vote.h[k]=net.h[k];
                code+=r.weights[k]*sgn(net.h[k]);
            }
            const int exact=(raw>0)-(raw<0),reduced=(code>0)-(code<0);
            disagreement+=exact!=reduced;
            const int sign=quantize ? reduced : exact;
            const int old=sgn(net.h[2]);
            changed_signs+=sign!=old;
            auto* p=scores+j*kActions;
            int before[kActions];
            std::copy_n(p,kActions,before);
            change_sign(z,j,old,sign,p);
            changed_scores+=!std::equal(before,before+kActions,p);

            // Save the unpaid energy feature. Watch::charge compensates
            // all native score changes from the subsequent fee debit.
            s.energy=clamp_i8(int(field<std::int16_t>(z.w.row,kEnergyOffset)[j])/8-16);
            s.id=z.w.ids()[j];
            assert(s.id);
            s.vote.value=raw;
            s.divisor=r.divisor;
            s.weights=r.weights;
        }
        Watch::charge(z,key,scores);
    }

    void after(Arena&,std::uint64_t tick) {
        for (int j=0;j<kCapacity;++j) if (samples[j].id) {
            ++audited;
            auto& s=samples[j];
            auto& a=owners[j];
            if (a.id!=s.id) {
                a.id=s.id;
                a.signs.clear();
                a.observed.clear();
            }
            const auto& native=sign_capture[j];
            assert(native.tick==tick && native.id==s.id && native.action==gate::action[j]);
            Key key{};
            for (int k=0;k<16;++k) key[k]=native.x[k];
            key[1]=s.energy;
            for (long x:s.vote.h) key[16]=key[16]*3+(x>0)-(x<0)+1;
            const int label=(s.vote.value>0)-(s.vote.value<0)+1;
            sign_error+=a.signs[key[16]].loss(label);
            auto& cell=a.observed[key];
            input_error+=cell.labels.loss(label);
            if (!native.unique) continue;
            ++unique;
            action_error+=cell.actions.loss(native.action);
            s.vote.tick=long(tick);
            s.vote.action=native.action;
            if (cell.first.action<0) cell.first=s.vote;
            if (cell.first.action==native.action) continue;
            // Under quantization the full input fixes every score.
            assert(!quantize);
            if (witness) continue;
            witness=1;
            std::cout<<"witness,"<<period<<','<<env.seed<<','<<quantize<<','<<s.id;
            for (int x:key) std::cout<<','<<x;
            for (long x:s.weights) std::cout<<','<<x;
            std::cout<<','<<s.divisor;
            cell.first.emit();
            s.vote.emit();
            std::cout<<'\n';
        }
    }
};

void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Compare>(parent,env,op);
    w->setup(*z);
    const auto mutation=z->w.header()[kMutationCount];
    sign_tracing=true;
    const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
    sign_tracing=false;
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    assert(w->audited==w->checks && w->action_error<=w->input_error && w->input_error<=w->sign_error);
    std::cout<<"result,"<<env.delay<<','<<env.seed<<','<<op;
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                 w->changed_signs,w->changed_scores,w->checks,w->disagreement,w->sign_error,
                 w->input_error,w->unique,w->action_error,w->witness}) std::cout<<','<<x;
    std::cout<<'\n';
    std::cout.flush();
    snapshot(*z,base+"."+std::to_string(env.delay)+"."+std::to_string(env.seed)+"."+std::to_string(op));
}
} // namespace signs
