// Observer inserted at the top of the original branch. No shared random stream.
    struct Watch {
        int idx=0, life=0, birth=0, s=0, count=0;
        bool pending=false;
    };
    struct Obs { int born=0, died=0, replaced=0, live=0, decisions=0; };
    std::map<std::string,int> marked;
    std::vector<int> valid(1);
    std::vector<Obs> obs(1);
    if(noise) {
        for(auto item:targets[id]) {
            marked.emplace(item.first,int(obs.size()));
            valid.push_back(item.second);
            obs.emplace_back();
        }
    }
    int serial=0;
    Watch w[N];
// --- decision
                auto& o=w[j];
                if(o.idx) {
                    auto& q=obs[o.idx];
                    ++q.decisions;
                    bool dies=x.energy+net<=0;
                    q.died+=dies;
                    if(o.pending) {
                        std::cerr<<"n "<<o.life<<' '<<tick+1<<' '<<u<<' '<<x.energy
                                 <<' '<<cue<<' '<<x.sign<<' '<<paid<<' '<<grab<<' '<<net<<'\n';
                        o.pending=false;
                    }
                    if(o.count>0 && o.count<=6 && cue==o.s && grab && net<0) {
                        std::cerr<<"l "<<o.life<<' '<<o.birth<<' '<<o.idx<<' '<<j<<' '
                                 <<tick+1<<' '<<o.count<<' '<<u<<' '<<x.energy<<' '
                                 <<cue<<' '<<x.sign<<' '<<paid<<' '<<dst<<'\n';
                        o.pending=!dies;
                    }
                    if(net>0 && (valid[o.idx] & (1<<k))) {
                        if(o.count>0 && o.s==cue) ++o.count;
                        else o.count=int(u==0);
                        o.s=cue;
                    } else o.count=0;
                }
// --- replacement
                ++serial;
                auto& o=w[slot];
                if(o.idx && pop[slot].energy>0) {
                    ++obs[o.idx].replaced;
                    if(o.pending) std::cerr<<"r "<<o.life<<'\n';
                }
                o={};
                if(noise) {
                    auto it=marked.find(child.g.text());
                    if(it!=marked.end()) {
                        o={it->second,serial,tick+1};
                        ++obs[o.idx].born;
                    }
                }
// --- end
    for(int j=0;j<N;++j) if(w[j].idx && pop[j].energy>0) {
        ++obs[w[j].idx].live;
        if(w[j].pending) std::cerr<<"c "<<w[j].life<<'\n';
    }
    for(int i=1;i<int(obs.size());++i) {
        const auto& q=obs[i];
        std::cerr<<"t "<<i<<' '<<q.born<<' '<<q.died<<' '<<q.replaced<<' '
                 <<q.live<<' '<<q.decisions<<'\n';
    }
