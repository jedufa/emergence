// One process per history. Counters stay outside the native row and chromosome.
#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
namespace opportunity {

struct Counts {
    long live{}, rest{}, ready{}, edges{}, directed{}, mutual{}, sites{}, winners{};
    long free_before{}, free_after{}, full{}, delivered{}, reserves{}, below{}, older{};
    long died{}, under30{}, young{}, old{}, dead_parent{}, dead_new_parent{}, starvation{}, lifespan{};
    long successors{}, both{}, new_parent{}, sample{};
    long waste{}, inhibited{}, resource{};
    void emit() const {
        for (auto v:{live,rest,ready,edges,directed,mutual,sites,winners,free_before,
                     free_after,full,delivered,reserves,below,older,died,under30,young,old,
                     dead_parent,dead_new_parent,starvation,lifespan,successors,both,
                     new_parent,sample,waste,inhibited,resource})
            std::printf("%ld,",v);
    }
};

struct Pair {
    int a, b, site;
    bool same(const Pair& other) const { return a==other.a && b==other.b; }
    bool operator==(const Pair&) const = default;
};

struct Offers {
    long edges{}, mutual{}, winners{}, births{}, same_pair{}, same_site{}, same_leader{};
    void emit() const {
        for (auto v:{edges,mutual,winners,births,same_pair,same_site,same_leader})
            std::printf("%ld,",v);
    }
};

struct Ledger {
    Counts q;
    Offers alt[4];
    // Index by UID. No loss on slot reuse or census boundaries.
    std::vector<unsigned char> bred=std::vector<unsigned char>(257,0);
    int expected[512]{};
    int living_parents{}, living_new_parents{};
    void reset() {
        q={};
        for (auto& m:alt) m={};
    }
    void death(std::uint64_t id,int age,int energy,int maximum) {
        ++q.died;
        q.under30+=age<30;
        q.young+=age<128;
        q.old+=age>=384;
        q.starvation+=energy<=0;
        q.lifespan+=age>maximum;
        if (bred.at(id)) {
            ++q.dead_parent;
            --living_parents;
            if (id>256) {
                ++q.dead_new_parent;
                --living_new_parents;
            }
        }
    }
    void child(std::uint64_t id,std::uint64_t a,std::uint64_t b,int x,int y,int minimum) {
        assert(id==bred.size() && a<b && x>=minimum && y>=minimum);
        bred.push_back(0);
        ++q.delivered;
        q.reserves+=x+y;
        q.below+=(x<60)+(y<60);
        q.older+=x;
        q.successors+=b>256;
        q.both+=a>256;
        for (auto parent:{a,b}) {
            if (!bred.at(parent)) {
                ++living_parents;
                if (parent>256) {
                    ++q.new_parent;
                    ++living_new_parents;
                }
                bred[parent]=1;
            }
        }
    }
};

struct Setting {
    Ledger* ledger{};
    int capacity{}, neighbors{}, offset{};
    bool inspect{};
    int left{}, n{}, eligible{}, rests{}, edges{}, directed{}, mutual{}, sites{}, winners{};
    bool audit{};
    std::vector<Pair> expected;
    unsigned next{};
    void accepted(int leader,int other,int site) {
        if (audit) {
            assert(next<expected.size());
            Pair birth{leader,other,site};
            assert(expected[next++]==birth);
        }
        assert(left>0);
        --left;
    }
};
static Setting current;
}
}
