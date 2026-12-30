// Compare an edited table to its parent without reference to canonical labels.
// Product states consist of a pair of rows and a sign context, at most 48.
// Distance ignores death and competition, so it lower-bounds the time needed.
namespace expression {
int distance(Word a, Word b, bool block) {
    struct Node { int x,y,sign,time; };
    Node pending[48];
    pending[0]={0,0,0,0};
    Word seen=1;
    int tail=1;
    for(int head=0;head<tail;++head) {
        auto [x,y,sign,t]=pending[head];
        for(int cue=-1;cue<=1;++cue) {
            if(!cue && !sign)continue;
            int k=3*x+cue+1, l=3*y+cue+1;
            int take=(a>>k)&1;
            if(take!=int((b>>l)&1))return t+1;
            for(int pay=-1;pay<=1;pay+=2) {
                if(cue && block && sign && sign!=pay)continue;
                int context=cue?pay:0;
                int pos=12+2*int(take && pay==cue);
                int u=(a>>(pos+4*k))&3, v=(b>>(pos+4*l))&3;
                int index=16*(context+3)%48 + 4*u+v;
                Word bit=Word(1)<<index;
                if(!(seen&bit)) {
                    seen|=bit;
                    pending[tail++]={u,v,context,t+1};
                }
                if(!cue)break;
            }
        }
    }
    return 0;
}

void count(const Observer& log,int live,const Counts& tally) {
    // All edits split by first realized consequence or by earliest barrier.
    struct Group { int n=0, read=0, kept=0, copies=0, end=0, zero=0; } groups[9];
    const auto& lives=log.lives;
    int size=int(lives.size()), covered=0, edits=0;
    assert(size==1+N+tally.born);
    std::vector<int> continuous(size);
    for(int i=size-1;i>0;--i) {
        auto& x=lives[i];
        if(!x.end)++continuous[i];
        if(!x.parent) {
            covered+=continuous[i];
            continue;
        }
        auto& prior=lives[x.parent];
        if(prior.g==x.g) {
            continuous[x.parent]+=continuous[i];
            continue;
        }
        ++edits;
        int d=distance(x.g,prior.g,true);
        int age=(x.end?x.end:65536)-x.born;
        int key=0;
        if(!d) {
            assert(!x.first_difference);
            if(distance(x.g,prior.g,false))key=1;
        } else if(!x.first_difference) {
            key=x.end==x.born?2:(age<d?3:4);
        } else {
            assert(x.first_read && x.first_read<=x.first_difference);
            assert(x.first_difference-x.born>=d && x.first_difference<=x.born+age);
            switch(x.delta) {
                case 7: key=5; break;
                case 9: key=6; break;
                case -7: key=7; break;
                case -9: key=8; break;
                default: std::abort();
            }
        }
        Group& g=groups[key];
        ++g.n;
        g.zero+=(x.end==x.born);
        g.end+=(!x.end);
        g.read+=(x.first_read!=0);
        if(!key)continuous[x.parent]+=continuous[i];
        else {
            g.kept+=(continuous[i]>0);
            g.copies+=continuous[i];
            covered+=continuous[i];
        }
    }
    assert(edits==tally.edits && covered==live);
    for(const auto& g:groups)
        std::cout<<g.n<<' '<<g.read<<' '<<g.kept<<' '<<g.copies<<' '<<g.end<<' '<<g.zero<<'\n';
}
}
