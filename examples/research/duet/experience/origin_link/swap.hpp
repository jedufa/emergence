        // Group [h,end) is already in increasing rank order. Find the first
        // alternative in each action / preceding-increment class.
        int first[2][3]{};
        std::fill_n(first[0],3,end);
        std::fill_n(first[1],3,end);
        for (int i=h;i<end;++i) {
            const int j=order[i],act=actions[j]==5;
            const int which=p.r[j].previous;
            assert(which>=0 && which<3);
            first[act][which]=std::min(first[act][which],i);
        }
        int pivot=-1,within=-1,across=-1;
        for (int i=h;i<end;++i) {
            const int j=order[i],act=actions[j]!=5;
            const int which=p.r[j].previous;
            const int same=first[act][which];
            const int other=std::min(first[act][(which+1)%3],first[act][(which+2)%3]);
            if (same==end || other==end) continue;
            pivot=j;
            within=order[same];
            across=order[other];
            break;
        }
        int partner=-1;
        int predicted=0;
        if (pivot>=0) {
            assert(actions[within]==actions[across] && actions[pivot]!=actions[within]);
            assert(p.r[pivot].previous==p.r[within].previous && p.r[pivot].previous!=p.r[across].previous);
            auto value=[&](int j){return a.value*(spoiled[pos[j]] ? -1 : 1);};
            auto delta=[&](int j){return (actions[pivot]==5 ? 1 : -1)*(value(j)-value(pivot));};
            int same=delta(within),cross=delta(across);
            ++p.swaps;
            p.same+=same;
            p.cross+=cross;
            p.wins+=same>cross;
            p.losses+=same<cross;
            if (p.mode) {
                partner=p.mode==1 ? within : across;
                predicted=p.mode==1 ? same : cross;
            }
        }
        int actual=0;
