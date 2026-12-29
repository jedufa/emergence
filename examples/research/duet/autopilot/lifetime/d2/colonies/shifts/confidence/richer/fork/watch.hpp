// Appended after the original table and population definitions. This is
// independent bookkeeping. No operation here advances a random stream.
#include <fstream>
#include <optional>
#include <tuple>

constexpr int pool_id=12000095, begin_tick=260353, end_tick=262144;
constexpr int newborn=594928, parent_id=594705, target_bit=64;
const std::string source_table="11141431340007052370000527373343320545177763502331704570";
const std::string new_table=   "11141431340007052370020527373343320545177763502331704570";

struct Streams {
    Random food, space, mut, signs, modes, other, length;
};
struct Frame {
    Colony pop;
    int live, serial;
    Streams random;
};
std::optional<Frame> anchor_frame, reference;
int focal=-1;

struct Family {
    int born=0, died=0, removed=0, changes=0, steps=0;
    int members=1, peak=1, peak_tick=begin_tick;
    void finish(int t) {
        steps+=members;
        members=1+born-died-removed;
        assert(0<=members && members<=N);
        if(members>peak) { peak=members; peak_tick=t; }
    }
    void verify(const Colony& pop) const {
        int count=0;
        for(const auto& x:pop) count+=x.energy>0 && x.tag;
        assert(count==members);
    }
    auto data() const {
        return std::make_tuple(members,peak,peak_tick,steps,born,died,removed,changes);
    }
    void write(std::ostream& out,int id,int reverted,int tick) const {
        out<<id<<' '<<reverted<<' '<<tick-begin_tick<<' '<<members<<' '
           <<peak<<' '<<peak_tick<<' '<<steps<<' '<<born<<' '<<died<<' '
           <<removed<<' '<<changes<<'\n';
    }
};
Family original_family;

void birth(const Rich& p, Rich& son, int& next, int t, bool exposed, Family& f) {
    son.person=next++;
    son.tag=p.tag;
    if(p.tag) {
        ++f.born;
        f.changes+=son.g.code!=p.g.code;
    }
    if(exposed && son.person==newborn) {
        assert(t==begin_tick && p.person==parent_id && p.g.text()==source_table);
        auto expected=p.g;
        assert(expected.flip(target_bit) && expected.code==son.g.code);
        assert(son.g.text()==new_table && !son.tag);
        son.tag=true;
    }
}

void capture(const Frame& frame) {
    assert(!anchor_frame && focal<0);
    anchor_frame=frame;
    std::ofstream out("population.txt");
    for(int j=0;j<N;++j) {
        const auto& x=frame.pop[j];
        if(x.tag) {
            assert(focal<0 && x.person==newborn && x.energy==64 && x.state==0 && !x.gap);
            assert(x.g.text()==new_table);
            focal=j;
        }
        out<<j<<' '<<x.person<<' '<<x.sign<<' '<<x.rule<<' '<<x.state<<' '
           <<x.energy<<' '<<x.gap<<' '<<x.first<<' '<<x.tag<<' '<<x.g.text()<<'\n';
    }
    out.close();
    assert(out.good() && focal>=0);
}

void match(const Frame& copy,const Family& f) {
    const auto& full=reference.value();
    assert(copy.live==full.live && copy.serial==full.serial && f.data()==original_family.data());
    for(int j=0;j<N;++j) {
        const auto& a=copy.pop[j];
        const auto& b=full.pop[j];
        assert(a.g.code==b.g.code && a.sign==b.sign && a.rule==b.rule && a.state==b.state);
        assert(a.energy==b.energy && a.gap==b.gap && a.first==b.first);
        assert(a.person==b.person && a.tag==b.tag);
    }
    const auto& a=copy.random;
    const auto& b=full.random;
    assert(a.food.core==b.food.core && a.space.core==b.space.core && a.mut.core==b.mut.core);
    assert(a.signs.core==b.signs.core && a.modes.core==b.modes.core);
    assert(a.other.core==b.other.core && a.length.core==b.length.core);
}
