// D2, slow changes, four rows. The only intervention points are placement
// and the entrant's table. No marker below participates in a decision.
#include "source.hpp"
#include <algorithm>
#include <tuple>
#include <optional>

namespace {
constexpr int follow = 512, repeats = 32;
constexpr int cuts[] = {4096, 16384, 65536};

struct Streams {
    Random food, space, mutate, signs, regimes;
    static Streams archived(int id) {
        return {Random(41891380000ULL+id), Random(55172900000ULL+id),
                Random(59571130000ULL+id), Random(81385000000ULL+id),
                Random(74199000000ULL+id)};
    }
    static Streams fresh(int donor, int r) {
        Word base = 726171000000000ULL + 1024ULL*(donor-6000000) + 16*r;
        return {Random(base+1), Random(base+2), Random(base+3),
                Random(base+4), Random(base+5)};
    }
    auto state() const {
        return std::tie(food.core, space.core, mutate.core, signs.core, regimes.core);
    }
};

enum Mark { kin=1, continuous=2, entrant=4 };
struct Endpoint {
    int family=0, chain=0, root=0;
};
std::ostream& operator<<(std::ostream& out, const Endpoint& e) {
    return out << ' ' << e.family << ' ' << e.chain << ' ' << e.root;
}
struct Pool {
    World cells{};
    std::array<int, N> ids{}, marks{};
    Counts counts;
    int live=N, tick=0;

    Endpoint measure() const {
        Endpoint e;
        for (int j=0; j<N; ++j) {
            assert((cells[j].energy>0)==(ids[j]!=0));
            if (marks[j]) {
                assert(ids[j] && (marks[j]&kin));
                ++e.family;
                if (marks[j]&continuous) { assert(exact(cells[j].g)); ++e.chain; }
                if (marks[j]&entrant) ++e.root;
            }
        }
        assert(e.root<=1 && e.family<=live);
        return e;
    }
};
auto fields(const Cell& x) {
    return std::tie(x.g, x.sign, x.rule, x.state, x.energy, x.gap);
}
auto totals(const Counts& c) {
    return std::tie(c.born, c.died, c.replaced, c.choices, c.gaps, c.flips,
                    c.edits, c.upper, c.bad, c.takes);
}
void equal(const Pool& a, const Pool& b) {
    assert(a.live==b.live && a.tick==b.tick && totals(a.counts)==totals(b.counts));
    assert(a.ids==b.ids && a.marks==b.marks);
    for (int j=0; j<N; ++j) assert(fields(a.cells[j])==fields(b.cells[j]));
}

struct Birth { Cell cell; int id, mark; };
struct Batch {
    int nk=0, nf=0;
    std::array<int,N> vacant{};
    std::array<Birth,N> kids{};
};
struct Anchor {
    int slot=-1, options=0, displaced=0, overwritten_by=0;
    Pool pool;
    bool retained() const { return slot>=0 && (pool.marks[slot]&entrant); }
};
struct Gain {
    int id=0, parent=0, born=0, end=0, reason=0, overwritten_by=0;
    Word original=0;
    Cell baby{};
    Anchor actual, other;
    std::optional<Streams> tail;
    Endpoint after{-1,-1,-1};

    void removed(int tick, int replacement=0) {
        assert(id && !end);
        end=tick;
        reason=replacement ? 2 : 1;
        overwritten_by=replacement;
    }
};

// Exactly the archived offer, memory, division, single-bit mutation and
// newborn draws. Track the first gain in proposal order, before placement.
void decide(Pool& p, Streams& s, Batch& batch, Gain* gain) {
    ++p.tick;
    Counts& c=p.counts;
    for (int j=0; j<N; ++j) {
        Cell& x=p.cells[j];
        if (x.energy<=0) { batch.vacant[batch.nf++]=j; continue; }
        ++c.choices;
        c.upper+=x.state>=2;
        int cue=0;
        if (x.gap) {
            x.gap=false;
            ++c.gaps;
            int change=s.regimes(16)<1;
            c.flips+=change;
            x.rule^=change;
            if (x.rule) x.sign=-x.sign;
        } else {
            cue=2*s.food(2)-1;
            x.gap=s.food(5)==0;
        }
        int bit=3*x.state+1+cue;
        int gather=(x.g>>bit)&1;
        int net=-1-gather+gather*(x.sign==cue?8:-8);
        c.takes+=gather;
        c.bad+=gather && net<0;
        x.energy+=net;
        if (x.energy<=0) {
            if (gain && (p.marks[j]&entrant)) gain->removed(p.tick);
            ++c.died;
            p.ids[j]=p.marks[j]=0;
            batch.vacant[batch.nf++]=j;
            continue;
        }
        x.state=transition(x.g,bit,net>0);
        if (x.energy<128) continue;
        x.energy-=64;
        ++c.born;
        Word g=x.g;
        if (s.mutate(4)==0) {
            Word candidate=g^(Word(1)<<s.mutate(60));
            if (valid(candidate)) {g=candidate; ++c.edits;}
        }
        int mark=p.marks[j]&kin;
        if ((p.marks[j]&continuous) && exact(g)) mark|=continuous;
        Birth baby{{g,2*s.signs(2)-1,s.signs(2)},N+int(c.born),mark};
        if (gain && !gain->id && g!=x.g && exact(g)) {
            assert(!exact(x.g));
            gain->id=baby.id;
            gain->parent=p.ids[j];
            gain->born=p.tick;
            gain->original=x.g;
            gain->baby=baby.cell;
            baby.mark=kin|continuous|entrant;
        }
        batch.kids[batch.nk++]=baby;
    }
}

// Reroute exactly one proposal. Keep the archived draw and consume no
// additional shared draws. Later proposals still use swap-and-pop order.
void place(Pool& p, Streams& s, Batch& b, Gain* gain=nullptr,
           Anchor* anchor=nullptr, Random* reroute=nullptr) {
    for (int k=0; k<b.nk; ++k) {
        const auto& baby=b.kids[k];
        int options=b.nf ? b.nf : N;
        int index=s.space(options);
        if (anchor && (baby.mark&entrant)) {
            if (reroute) {
                assert(options>1);
                int other=(*reroute)(options-1);
                index=other+(other>=index);
            }
            anchor->options=options;
            anchor->slot=b.nf ? b.vacant[index] : index;
            anchor->displaced=p.ids[anchor->slot];
        }
        int slot=index;
        if (b.nf) {
            slot=b.vacant[index];
            --b.nf;
            b.vacant[index]=b.vacant[b.nf];
        } else {
            ++p.counts.replaced;
            if (p.marks[slot]&entrant) {
                if (gain) gain->removed(p.tick,baby.id);
                if (anchor) anchor->overwritten_by=baby.id;
            }
        }
        p.cells[slot]=baby.cell;
        p.ids[slot]=baby.id;
        p.marks[slot]=baby.mark;
    }
    p.live=N-b.nf;
    if (anchor) anchor->pool=p;
}

void branch(Pool& p, Streams& s, Batch& batch, Gain& gain, int donor) {
    Pool pre=p, sham=p;
    Streams original=s, sham_streams=s;
    Batch undo=batch, alternative=batch;
    place(p,s,batch,&gain,&gain.actual);
    gain.tail=s;
    place(sham,sham_streams,undo);
    equal(p,sham);
    assert(s.state()==sham_streams.state() && gain.actual.slot>=0);
    if (gain.actual.options==1) return;
    Random separate(88190000000ULL+donor);
    place(pre,original,alternative,nullptr,&gain.other,&separate);
    assert(gain.other.slot>=0 && gain.other.slot!=gain.actual.slot &&
           gain.other.options==gain.actual.options && s.state()==original.state());
}

// The instrument also emits the untouched census lines for Python to
// compare to the independent per-origin archive hashes.
using Stages = std::array<Pool,3>;
Endpoint history(int id, Gain* gain, Stages* stages) {
    Streams s=Streams::archived(id);
    Random init(98255150000ULL+id);
    Pool p;
    for (int j=0; j<N; ++j) {
        int a=legal[init(6)];
        int b=legal[init(6)];
        p.cells[j]={duplicate(a,b,init(4096)),2*s.signs(2)-1,s.signs(2)};
        p.ids[j]=j+1;
        assert(!exact(p.cells[j].g));
    }
    Batch batch;
    int stage=0;
    for (int cut:cuts) {
        while (p.tick<cut && p.live) {
            batch.nf=batch.nk=0;
            decide(p,s,batch,gain);
            if (gain && gain->born==p.tick) branch(p,s,batch,*gain,id);
            else place(p,s,batch,gain);
            if (gain && gain->id && gain->born+follow==p.tick) gain->after=p.measure();
        }
        snapshot(id,1,1,cut,p.tick,p.live,p.counts,p.cells);
        if (stages) (*stages)[stage++]=p;
    }
    if (!p.live && gain && gain->id && p.tick<gain->born+follow && gain->born+follow<=cuts[2]) gain->after={};
    return p.measure();
}

void run(Pool& p, Streams& s, int steps=follow, bool kin_only=false) {
    Batch b;
    for (int t=0; t<steps && p.live; ++t) {
        b.nk=b.nf=0;
        decide(p,s,b,nullptr);
        place(p,s,b);
        // Kin loss is absorbing. Never short-circuit a world parity test.
        if (kin_only && t%32==31 && !p.measure().family) break;
    }
}

void introduce(Pool& p, int j, const Gain& gain, Word word) {
    p.live+=!p.ids[j];
    p.cells[j]=gain.baby;
    p.cells[j].g=word;
    // The donor serial is local to its source. Use an out-of-band
    // resident identifier in the unrelated recipient.
    p.ids[j]=-1;
    p.marks[j]=kin|entrant|(exact(word) ? continuous : 0);
}

Endpoint outcome(Pool p, Streams s, int j, const Gain& gain, Word word) {
    introduce(p,j,gain,word);
    run(p,s,follow,true);
    return p.measure();
}

int control(Pool p, Streams s, int j, const Gain& gain) {
    Pool sham=p;
    Streams restarted=s;
    introduce(sham,j,gain,gain.baby.g);
    sham.cells[j]=p.cells[j];
    sham.ids[j]=p.ids[j];
    sham.marks[j]=p.marks[j];
    sham.live=p.live;
    equal(p,sham);
    run(p,s);
    run(sham,restarted);
    equal(p,sham);
    assert(s.state()==restarted.state());
    return p.live;
}

// Separate descriptive replay. Continue the recorded process streams
// to the actual historical cutoff, which differs in distance by donor.
Endpoint suffix(const Anchor& a, const Gain& gain, Word word) {
    if (!a.retained()) return {};
    Pool p=a.pool;
    Streams s=*gain.tail;
    if (word!=gain.baby.g) {
        p.cells[a.slot].g=word;
        p.marks[a.slot]=kin|entrant;
    }
    run(p,s,cuts[2]-gain.born,true);
    return p.measure();
}

Word silent(Word g) {
    for (int bit=0; bit<12; ++bit)
        if (bit%3==1 || !(g>>bit&1)) return g^(Word(1)<<(14+4*bit));
    std::abort();
}

void experiment(int donor, int recipient) {
    Gain g;
    Stages recipients;
    auto last=history(donor,&g,nullptr);
    history(recipient,nullptr,&recipients);
    std::cout << "G " << donor << ' ' << recipient << ' ' << g.id;
    if (!g.id) { std::cout << '\n'; return; }
    Word neutral=silent(g.original);
    std::cout << ' ' << g.parent << ' ' << g.born << ' ' << g.original << ' '
              << g.baby.g << ' ' << neutral << ' ' << g.baby.sign << ' ' << g.baby.rule
              << ' ' << g.actual.slot << ' ' << g.actual.options << ' ' << g.actual.retained()
              << ' ' << g.other.slot << ' ' << g.other.retained()
              << ' ' << g.end << ' ' << g.reason << ' ' << g.overwritten_by
              << g.after << last << '\n';
    for (const auto& a:{&g.actual,&g.other}) if (a->slot>=0) {
        auto edited=suffix(*a,g,g.baby.g);
        if (a==&g.actual) {
            assert(a->overwritten_by==(g.end==g.born ? g.overwritten_by : 0));
            assert(edited.family==last.family && edited.chain==last.chain && edited.root==last.root);
        }
        std::cout << "S " << a->slot << ' ' << a->displaced << ' ' << a->overwritten_by
                  << edited << suffix(*a,g,g.original) << '\n';
    }
    for (int r=0; r<repeats; ++r) {
        const Streams fresh=Streams::fresh(donor,r);
        for (const auto& a:{&g.actual,&g.other}) {
            if (a->slot<0) continue;
            std::cout << "P " << r << ' ' << a->slot;
            for (Word w:{g.baby.g,g.original}) {
                if (a->retained()) {
                    assert(fields(a->pool.cells[a->slot])==fields(g.baby));
                    std::cout << outcome(a->pool,fresh,a->slot,g,w);
                } else std::cout << Endpoint{};
            }
            std::cout << '\n';
        }
        for (const auto& p:recipients) if (p.live) {
            int j=g.actual.slot;
            std::cout << "R " << r << ' ' << p.tick << ' ' << p.ids[j];
            for (Word w:{g.baby.g,g.original,neutral})
                std::cout << outcome(p,fresh,j,g,w);
            std::cout << ' ' << control(p,fresh,j,g) << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc!=3) return 1;
    std::ios::sync_with_stdio(false);
    experiment(std::stoi(argv[1]),std::stoi(argv[2]));
    return !std::cout.flush();
}
