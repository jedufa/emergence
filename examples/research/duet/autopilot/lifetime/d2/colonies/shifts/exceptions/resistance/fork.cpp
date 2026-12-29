// Concatenated after the simulator types. Diagnostic colonies are clonal.
struct Event {
    int valid=0, change=0, misleading=0, correct=0, energy=0, next_gap=0;
};
struct Follow {
    int alive=1, births=0, net=0, seen=0, first=0, first_cue=0;
};
struct Environment {
    Colony pop;
    Genome genome;
    int bad, before, keep;
    Random food, space, signs, modes, coins, lengths;
    std::array<int,N> changed{}, prior{};

    Environment(Word seed,int exposure,int context,int kept,std::string code):
        bad(exposure),before(context),keep(kept),food(seed),space(seed+1),
        signs(seed+2),modes(seed+3),coins(seed+4),lengths(seed+5) {
        assert(code.size()==56);
        for(int i=0;i<56;++i) genome.code[i]=code[i]-'0';
        for(auto& x:pop) x={genome,2*signs(2)-1,signs(2)};
    }

    int step(int focal,Follow& view,Event& selected,
             Random* draw=nullptr,int* count=nullptr) {
        std::array<Event,N> events{};
        std::vector<int> free;
        std::vector<Rich> kids;
        for(int i=0;i<N;++i) {
            auto& x=pop.at(i);
            if(x.energy<=0) {free.push_back(i);continue;}
            int cue=0, paid=x.sign;
            bool first=x.first, error=false;
            if(x.gap) {
                if(!--x.gap) {
                    x.first=true;
                    prior[i]=(x.rule && x.sign==-1);
                    changed[i]=modes(16)==0;
                    x.rule^=changed[i];
                    if(x.rule) x.sign=-x.sign;
                }
            } else {
                int coin=coins(8);
                error=x.first && coin<bad;
                x.first=false;
                if(error) paid=-paid;
                cue=2*food(2)-1;
                if(food(5)==0) x.gap=1+lengths(5);
            }
            int u=x.state, k=1+cue;
            int eat=(genome.code[u]>>k)&1;
            int net=-1-eat+eat*(paid==cue?8:-8);
            x.energy+=net;
            if(i==focal) {
                if(!view.seen) {view.first=net;view.first_cue=cue;}
                ++view.seen;
                view.net+=net;
            }
            if(x.energy<=0) {
                if(i==focal) view.alive=0;
                free.push_back(i);
                continue;
            }
            x.state=genome.code[8+6*u+2*k+(net>0)];
            if(focal<0 && first && u==before && cue==1 && net==-10) {
                assert(x.state==keep);
                events[i]={1,changed[i],int(error),prior[i],x.energy,x.gap};
            }
            if(x.energy<128) continue;
            if(i==focal) ++view.births;
            x.energy-=64;
            kids.push_back({genome,2*signs(2)-1,signs(2)});
        }
        for(const auto& child:kids) {
            int slot;
            if(free.empty()) slot=space(N);
            else {
                int j=space(free.size());
                slot=free[j];free[j]=free.back();free.pop_back();
            }
            if(slot==focal) view.alive=0;
            pop.at(slot)=child;
            events.at(slot).valid=0;
        }
        int chosen=-1;
        if(focal<0) for(int j=0;j<N;++j) if(events[j].valid) {
            if(draw && (*draw)(++*count)!=0) continue;
            selected=events[j];
            chosen=j;
            if(!draw) break;
        }
        return chosen;
    }

    Follow future(int slot) {
        Follow follow;
        Event ignored;
        for(int j=0;j<128 && follow.alive;++j) step(slot,follow,ignored);
        return follow;
    }
};

int main(int argc,char** argv) {
    bool late=argc==2 && std::string(argv[1])=="later";
    int id, before, kept, altered;
    std::string code;
    while(std::cin>>id>>code>>before>>kept>>altered) {
        for(int bad:{0,1}) for(int trial=0;trial<256;++trial) {
            Word seed=767500000000ULL+Word(id)*10000+bad*3000+trial*10;
            if(late) seed+=10000000000ULL;
            Environment world(seed,bad,before,kept,code);
            Event e{};
            Follow unused;
            int slot=-1,tick=0;
            if(!late) {
                while(slot<0 && tick<512) {++tick;slot=world.step(-1,unused,e);}
            } else {
                auto source=world;
                Random draw(seed+6);
                int seen=0;
                for(int t=1;t<=512;++t) source.step(-1,unused,e);
                e={};
                for(int t=513;t<=640;++t) {
                    int j=source.step(-1,unused,e,&draw,&seen);
                    if(j>=0) {world=source;slot=j;tick=t;}
                }
                assert((slot>=0)==bool(seen));
            }
            std::cout<<id<<' '<<bad<<' '<<trial<<' '<<tick<<' '<<slot<<' '
                     <<e.change<<' '<<e.misleading<<' '<<e.correct<<' '<<e.energy<<' '<<e.next_gap;
            if(slot<0) {
                for(int j=0;j<12;++j) std::cout<<" 0";
            } else {
                assert(world.pop.at(slot).state==kept && world.pop.at(slot).energy==e.energy);
                auto other=world;
                other.pop.at(slot).state=altered;
                auto retained=world.future(slot);
                auto swapped=other.future(slot);
                assert(retained.first_cue==swapped.first_cue);
                assert(bool(e.next_gap)==(retained.first_cue==0));
                if(!e.next_gap) {
                    assert(retained.first==-1 || swapped.first==-1);
                    assert((retained.first>0 || swapped.first>0)==
                           ((retained.first_cue==1)==bool(e.misleading)));
                }
                for(auto f:{retained,swapped}) {
                    std::cout<<' '<<f.births<<' '<<f.net<<' '<<f.seen<<' '
                             <<f.alive<<' '<<f.first<<' '<<f.first_cue;
                }
            }
            std::cout<<'\n';
        }
    }
}
