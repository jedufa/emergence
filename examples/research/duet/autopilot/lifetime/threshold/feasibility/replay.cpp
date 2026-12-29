// Use the same native body, intervention code and single-decision observer.
#include "../transplant.cpp"

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    diagonal::enabled=true;
    gate::duration=0;
    auto z=create(transfer::key,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,transfer::key,true);
    isolate(*z,0);
    transfer::setup(*z);
    auto meter=std::make_unique<RosterSample>(argv[1]);
    meter->seed=transfer::key;
    meter->prefix.close();
    meter->closed=true;
    assert(z->w.positions()[0]==0 && (trait(z->w,0,2)&3)==3 &&
           (trait(z->w,0,6)&127)==25 && (trait(z->w,0,1)&1)==0);

    const int n=transfer::read(0,8);
    if (!n) {
        auto w=observer(*meter);
        target_stock=0;
        Offer env(transfer::key);
        for (int i=0;i<9;++i) {
            assert(z->live());
            decision(*z,*w,env,0,0,true);
            assert(gate::action[0]==5);
        }
        return std::cout.flush() ? 0 : 1;
    }
    int food[8],cue[8],good[8];
    for (int t=0;t<n;++t) {
        food[t]=transfer::read(7,159);
        cue[t]=transfer::read(-16,127);
        good[t]=transfer::read(0,1);
    }
    std::unique_ptr<Arena> copies[2];
    for (int i:{0,1}) {
        auto& current=copies[i];
        current=std::make_unique<Arena>(*z);
        auto w=observer(*meter);
        Offer env(transfer::key);
        for (int t=0;t<n;++t) {
            target_stock=food[t];
            decision(*current,*w,env,0,cue[t],good[t]!=i);
            assert(gate::action[0]==5 && current->live());
        }
    }
    const int m=transfer::read(0,1024);
    for (int j=0;j<m;++j) {
        const int stock=transfer::read(7,159);
        const int scent=transfer::read(-16,127);
        const int last=transfer::read(0,3);
        for (int i:{0,1}) for (int mode=0;mode<=last;++mode)
            transfer::probe(*copies[i],*copies[1-i],*meter,stock,scent,
                            transfer::Intervention(mode));
    }
    return std::cout.flush() ? 0 : 1;
}
