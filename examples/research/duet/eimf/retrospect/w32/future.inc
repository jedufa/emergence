// Earned-only continuation on exactly two balanced cue packets.
using Order=array<int,8>;
struct Outcome {
    int first[2]{}, hit[2][2]{};
    int advantage(int m) const { return hit[m][m]-hit[m][1-m]; }
    bool operator==(const Outcome&) const=default;
};
Outcome future(const Circuit& a,const Program& p,const Pair& start,int j,
               const Order& order,const array<Arm,2>* check_arms=nullptr) {
    Outcome z;
    for (int map=0;map<2;++map) {
        Pair state=start;
        for (int t=0;t<8;++t) {
            int k=order[t], target=p.want[j][k];
            if (map) target=5-target;
            int choices[2]{};
            for (int b=0;b<2;++b) {
                H h=p.cues[k].apply(a,state[b]);
                choices[b]=a.choose(h);
                int price=payment(choices[b],target);
                if (check_arms && map==b) {
                    const auto& original=(*check_arms)[b];
                    int u=stops[j]+t;
                    check(choices[b]==original.actions[u] && price==original.paid[u]
                            && h==original.offered[u],"archived continuation");
                }
                z.hit[map][b]+=choices[b]==target;
                state[b]=a.step(h,price);
            }
            if (!z.first[map] && choices[0]!=choices[1]) z.first[map]=t+1;
        }
    }
    return z;
}
struct Matched {
    Outcome actual;
    int first{}, split{}, total[2]{}, minsum{}, maxsum{}, minimum[2]{}, maximum[2]{};
    int positive{}, negative{};
    Matched(const Circuit& a,const Program& p,const Pair& start,int j,
            const array<Arm,2>& arms,const Search& bfs) {
        Order archived{};
        copy_n(p.sequence.begin()+stops[j],8,archived.begin());
        actual=future(a,p,start,j,archived,&arms);
        if (bfs.status!="open" && (bfs.status!="found" || bfs.depth>8)) {
            check(!actual.first[0] && !actual.first[1],"no short difference");
            return;
        }
        Order order{0,1,2,3,0,1,2,3};
        int permutations=0, matched=0;
        do {
            do {
                auto z=future(a,p,start,j,order);
                if (order==archived) {
                    ++matched;
                    check(z==actual,"archived packet order");
                }
                int sum=0;
                for (int m=0;m<2;++m) {
                    int d=z.advantage(m);
                    total[m]+=d;
                    sum+=d;
                    minimum[m]=permutations?min(minimum[m],d):d;
                    maximum[m]=permutations?max(maximum[m],d):d;
                    if (z.first[m]) {
                        check(bfs.status=="open" || z.first[m]>=bfs.depth,"shortest path");
                        if (!first || z.first[m]<first) first=z.first[m];
                    }
                }
                split+=(z.first[0] || z.first[1]);
                minsum=permutations?min(minsum,sum):sum;
                maxsum=permutations?max(maxsum,sum):sum;
                positive+=sum>0;
                negative+=sum<0;
                ++permutations;
            } while (next_permutation(order.begin()+4,order.end()));
        } while (next_permutation(order.begin(),order.begin()+4));
        check(permutations==576 && matched==1,"two packets");
    }
    void write(ostream& os) const {
        for (int m=0;m<2;++m)
            os<<','<<actual.first[m]<<','<<actual.hit[m][m]<<','<<actual.hit[m][1-m];
        os<<','<<first<<','<<split<<','<<total[0]<<','<<total[1]
          <<','<<minimum[0]<<','<<maximum[0]<<','<<minimum[1]<<','<<maximum[1]
          <<','<<minsum<<','<<maxsum<<','<<positive<<','<<negative;
    }
};
