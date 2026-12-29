#include "model.hpp"

struct Draw {
    int cue,gap,change,locus,food,rule;
    Number placement;
};
struct Pending {int parent;bool related;};
enum Mark {outside,root,kin};
struct Totals {
    int births=0,died=0,removed=0,turns=0,seen=0,right=0,first_delta=0,first_birth=0;
    void print(int alive,int family) const {
        assert(died+removed+alive==1);
        std::cout<<' '<<births<<' '<<died<<' '<<removed<<' '<<alive<<' '<<family<<' '
                 <<turns<<' '<<seen<<' '<<right<<' '<<first_delta<<' '<<first_birth;
    }
};

struct Trial {
    World pop;
    std::array<Mark,size_world> tag{};
    Totals result;
    Engine reserve;
    int rate;
    bool awaiting=false;

    Trial(const World& world,int chosen,int start,int q,Number seed)
        : pop(world),reserve(seed),rate(q) {
        if (chosen<0) result.removed=1;
        else {
            tag[chosen]=root;
            pop[chosen].state=start;
        }
    }

    void advance(const std::array<Draw,size_world>& step) {
        std::array<int,size_world> holes;
        std::array<Pending,size_world> infants;
        int available=0,born=0;
        for (int j=0;j<size_world;j++) {
            auto& x=pop[j];
            if (x.energy<=0) {
                holes[available++]=j;
                continue;
            }
            const auto& d=step[j];
            const bool focus=tag[j]==root;
            const int cue=x.blank ? 0:d.cue;
            if (cue==0) {
                if (d.change<(focus?rate:1)) x.rule=1-x.rule;
                x.food*=x.rule?-1:1;
            }
            x.blank=cue!=0 && d.gap;
            int earned=apply(x,cue);
            if (focus) {
                result.turns++;
                if (awaiting && !result.seen) {
                    assert(cue!=0);
                    result.seen=1;
                    result.first_delta=earned;
                    result.first_birth=x.energy>=128;
                    result.right=earned==6 || (earned==-1 && cue!=x.food);
                }
                awaiting=cue==0;
            }
            if (x.energy<=0) {
                if (focus) ++result.died;
                tag[j]=outside;
                holes[available++]=j;
            } else if (x.energy>=128) {
                x.energy-=64;
                result.births+=focus;
                infants[born++]={j,tag[j]!=outside};
            }
        }
        // Save all genomes before any queued offspring displaces a parent.
        std::array<Number,size_world> parents;
        for (int i=0;i<born;i++) parents[i]=pop[infants[i].parent].g;
        for (int i=0;i<born;i++) {
            auto& d=step[infants[i].parent];
            int index=pick(reserve,available?available:size_world,d.placement);
            int slot=index;
            if (available) {
                slot=holes[index];
                std::swap(holes[index],holes[--available]);
            }
            if (tag[slot]==root) ++result.removed;
            tag[slot]=infants[i].related?kin:outside;
            pop[slot]={inherit(parents[i],d.locus),d.food,d.rule};
        }
    }
    void emit() const {
        result.print(std::count(tag.begin(),tag.end(),root),
                     size_world-std::count(tag.begin(),tag.end(),outside));
    }
};

int main() {
    int id,arm,tick,actor,slot,corrected,old;
    while (std::cin>>id>>arm>>tick>>actor>>slot>>corrected>>old) {
        World pop{};
        if (slot>=0) {
            for (auto& x:pop) {
                std::cin>>x.g>>x.food>>x.rule>>x.state>>x.energy>>x.blank;
                assert(valid(x.g) && std::abs(x.food)==1 && x.state>=0 && x.state<4);
                assert((x.rule==0||x.rule==1) && (x.blank==0||x.blank==1) && x.energy<128);
            }
            auto& x=pop[slot];
            int code=label_map(x.g);
            assert(x.energy>0 && x.state==corrected);
            int actual=2*x.rule+(x.food==1);
            assert(label(code,corrected)==actual && label(code,old)==(actual^2));
        }
        constexpr int rates[]={1,8,0,16};
        for (int episode=0;episode<32;episode++) {
            Engine stream(9821000000000ULL+64*id+episode);
            Number seed=9822000000000ULL+64*id+episode;
            std::vector<Trial> branches;
            branches.reserve(8);
            for (int q:rates) for (int s:{corrected,old})
                branches.emplace_back(pop,slot,s,q,seed);
            if (slot>=0) for (int t=0;t<128;t++) {
                std::array<Draw,size_world> step;
                for (auto& d:step) {
                    d.cue=sign_draw(stream);
                    d.gap=pick(stream,5)==0;
                    d.change=pick(stream,16);
                    d.locus=mutation(stream);
                    d.food=sign_draw(stream);
                    d.rule=pick(stream,2);
                    d.placement=stream();
                }
                for (int i=0;i<8;i+=2) {
                    Trial& a=branches[i];
                    Trial& b=branches[i+1];
                    if (a.tag[slot]==root && b.tag[slot]==root) {
                        auto& l=a.pop[slot];
                        auto& r=b.pop[slot];
                        assert(l.g==r.g && l.blank==r.blank && l.rule==r.rule && l.food==r.food);
                        if (!a.result.seen) assert(l.energy==r.energy);
                    }
                    a.advance(step);
                    b.advance(step);
                    assert(a.result.seen==b.result.seen);
                }
            }
            for (int i=0;i<4;i++) {
                std::cout<<id<<' '<<arm<<' '<<episode<<' '<<rates[i];
                branches[2*i].emit();
                branches[2*i+1].emit();
                std::cout<<'\n';
            }
        }
    }
    assert(std::cin.eof());
}
