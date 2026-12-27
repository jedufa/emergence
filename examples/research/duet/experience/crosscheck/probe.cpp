// Exercises production primitives on synthetic chromosomes. No world tick runs.
#include "../growth/field.hpp"
using namespace growth;

namespace {
template<class Sequence>
void emit(const Sequence& values) {
    for (auto v:values) std::cout << ' ' << int(v);
}

void check_addresses() {
    // Every row contains the local coefficients, both directions to each
    // earlier unit, and its own diagonal. No address may be reused.
    int address=0;
    for (int i=0;i<128;++i) {
        assert(input(i)==address++);
        assert(rank(i)==address++);
        for (int k=0;k<kActions;++k) assert(motor(i,k)==address++);
        for (int j=0;j<i;++j) {
            assert(link(i,j)==address++);
            assert(link(j,i)==address++);
        }
        assert(link(i,i)==address++ && address==length(i+1));
    }
    for (int k=0;k<address;++k) {
        if (k<22) std::cout << legacy(k) << ' ';
        else assert(legacy(k)==k);
    }
    std::cout << '\n';
    Strand a;
    for (int n=1;n<128;++n) {
        a.reset(n);
        for (int k=0;k<length(n);++k) a.bases[k]=Allele(k%7-3);
        auto before=a.bases;
        a.edit(n+1,0);
        assert(std::equal(before.begin(),before.end(),a.bases.begin()));
        a.edit(n);
        assert(a.bases==before);
        a.edit(n+1);
        for (int k=length(n);k<length(n+1);++k) assert(!a.read(k));
        assert(a.read(length(n+1))==0);
    }
}

void check_shared_draws() {
    // Identical ancestral addresses must see the same point edits even
    // when an extra blank row is physically present on one strand.
    for (int rate:{0,8,537,1024}) for (int side:{0,1}) {
        Strand full;
        full.reset(128);
        const uint2 key{73,0xffffffffu};
        full.mutate(key,498,side,rate);
        for (int width:{1,2,3,7,127}) {
            Strand prefix;
            prefix.reset(width);
            prefix.mutate(key,498,side,rate);
            assert(std::equal(prefix.bases.begin(),prefix.bases.end(),full.bases.begin()));
        }
    }
}

void check_duplication() {
    // A diagonal cannot act before duplication. With index order its
    // copied value can become a real edge, even with no point edits.
    Pair germ;
    germ.reset(1);
    auto& strand=germ.copy[0];
    strand.bases[input(0)]=1;
    strand.bases[link(0,0)]=-1;
    strand.bases[motor(0,5)]=1;
    Circuit net;
    net.express(germ,false);
    assert(net.edges.empty() && net.depth()==1);
    strand.edit(2,0);
    net.express(germ,false);
    assert(net.edges.size()==1 && net.depth()==2);
    net.step(40,limit);
    net.step(32,limit);
    assert((net.h==Values{32,-8}));
    int score[kActions];
    net.scores(net.h.data(),96,score);
    assert(score[5]==0);
    net.express(germ,true);
    assert(net.edges.empty() && net.depth()==1);
    net.step(40,limit);
    net.step(32,limit);
    net.scores(net.h.data(),96,score);
    assert(score[5]==192);
}

void sample(int id) {
    uint2 key{};
    Rule rule;
    bool mutate;
    int gain,bound,cutoff,energy,count,keep,change,value;
    std::cin >> key.x >> key.y >> rule.by_rank >> rule.ceiling >> rule.grow
             >> rule.shrink >> rule.point >> rule.duplicate >> mutate >> gain
             >> bound >> cutoff >> energy >> count >> keep >> change >> value;
    assert(std::cin && id>=0 && id<10000 && count>0 && count<=512);
    // Reuse a development initializer solely to obtain the real native
    // forager and UID map. Inject one synthetic birth into an occupied row.
    auto z=std::make_unique<WorldState>(1050000013,rule,60,cutoff,true,gain);
    z->reset();
    auto& w=z->w;
    auto* balance=field<std::int16_t>(w.row,kEnergyOffset);
    assert(balance[0]==30);
    auto decide=[&](int x,const int* adjustments=nullptr) {
        balance[0]=std::int16_t(x);
        return controller_action(w.row,0,memory::mask,key,0,adjustments);
    };
    assert(decide(cutoff-1)==5 && decide(cutoff)==0);
    for (int parent:{0,1}) for (int side:{0,1}) {
        auto& g=z->genes[parent];
        int n{};
        std::cin >> n >> g.silent[0][side] >> g.silent[1][side];
        assert(std::cin && n>=1 && n<=rule.ceiling);
        auto& strand=g.copy[side];
        strand.reset(n);
        for (auto& v:strand.bases) {
            int b{};
            std::cin >> b;
            assert(std::cin && b>=-3 && b<=3);
            v=Allele(b);
        }
    }
    constexpr int slot=2;
    LifecycleEventRow event{};
    event.event_kind=2;
    event.parent_a_id=w.ids()[0];
    event.parent_b_id=w.ids()[1];
    event.agent_id=257+id;
    w.ids()[slot]=event.agent_id;
    z->by_id.resize(event.agent_id+1);
    z->genes[slot].reset(rule.ceiling);
    z->net[slot].h.assign(rule.ceiling,673);
    z->arrive(slot,event,key,mutate);
    const auto& g=z->genes[slot];
    auto& net=z->net[slot];
    assert(std::all_of(net.h.begin(),net.h.end(),[](int h){return h==0;}));
    const auto t=z->tally;
    std::cout << id << ' ' << t.additions << ' ' << t.deletions << ' '
              << t.point_changes << ' ' << t.up_attempts << ' ' << t.down_attempts
              << ' ' << t.largest;
    for (int side:{0,1}) {
        const auto& strand=g.copy[side];
        std::cout << ' ' << strand.size << ' ' << g.silent[0][side]
                  << ' ' << g.silent[1][side];
        emit(strand.bases);
        for (int j=length(strand.size);j<length(net.size());++j) assert(!strand.read(j));
    }
    std::cout << ' ' << net.size() << ' ' << net.depth() << ' ' << net.edges.size();
    Trace history{};
    auto report=[&](const Values& h) {
        int scores[kActions];
        net.scores(h.data(),gain,scores);
        emit(h);
        emit(scores);
        std::cout << ' ' << decide(energy,scores);
    };
    for (int j=0;j<count;++j) {
        int x{};
        std::cin >> x;
        assert(std::cin);
        history.push(x);
        net.step(x,bound);
        report(net.h);
    }
    Values restored(net.size());
    history.replay(net,bound,restored.data(),128);
    assert(net.h==restored);
    history.replay(net,bound,restored.data(),keep,change,value);
    report(restored);
    history.replay(net,bound,restored.data(),std::max(keep,1),change,value,true);
    report(restored);
    std::cout << '\n';
}
}

int main() {
    check_addresses();
    check_shared_draws();
    check_duplication();
    int id;
    while (std::cin>>id) sample(id);
    return std::cin.eof() && std::cout.flush() ? 0 : 1;
}
