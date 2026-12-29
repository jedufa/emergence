// Passive recorder for the confirmation simulation. No calls to random streams.
// Every update uses the pre-action state, even for the charge that killed a cell.
struct Observation {
    int births=0, acted=0, divisions=0, eligible=0, lives=0, missed=0,
        harmful_first=0, lethal=0, acquired=0, no_contact=0, crossed=0,
        positive=0, negative=0, pos_take=0, neg_take=0, positive_gain=0,
        negative_gain=0, after_hold=0, after_flip=0, once=0, twice=0, both=0,
        same_tick=0, born_after=0, parents_after=0, died=0, evicted=0, alive=0;
    int ends[4][3]={};  // Before contact, before loss, before gap, before probe
    int example=-1, example_tick=-1;
    Word example_genome=0;
    void print(int id) const {
        std::cout<<"c "<<id;
        for (auto k:{births,acted,divisions,eligible,lives,missed,harmful_first,lethal,
                acquired,no_contact,crossed,positive,negative,pos_take,neg_take,
                positive_gain,negative_gain,after_hold,after_flip,once,twice,both,
                same_tick,born_after,parents_after,died,evicted,alive})
            std::cout<<' '<<k;
        for (auto& row:ends) for (int n:row) std::cout<<' '<<n;
        std::cout<<' '<<example<<' '<<example_tick<<' '<<example_genome<<'\n';
    }
};
struct Watch {
    int serial=0, completed=-1;
    unsigned char labels[4]={}, seen=0, stage=0, old_mode=0, alternate=0;
    bool exact=false, acted=false, before=false, current=false, observed=false,
         probe=false, expected=false, parent_after=false, second=false;
    static int next(Word g,int state,int cue,int rise=0) {
        return int((g>>(12+4*(3*state+1+cue)+2*rise))&3);
    }
    static int eat(Word g,int state,int cue) {return (g>>(3*state+cue+1))&1;}
    bool tracks(Word g) {
        int mask=0;
        for (int i=0;i<4;i++) {
            int row=(g>>(3*i))&7;
            if (row!=1 && row!=4) return false;
            int dest=next(g,i,0);
            labels[i]=(row==4)+2*(row!=int((g>>(3*dest))&7));
            mask|=1<<labels[i];
        }
        if (mask!=15) return false;
        for (int i=0;i<4;i++) {
            int code=labels[i],s=(code&1)*2-1;
            if (next(g,i,s,1)!=i || next(g,i,-s)!=i ||
                labels[next(g,i,s)]!=(code^3) ||
                labels[next(g,i,0)]!=(code^(code>>1))) return false;
        }
        return true;
    }
    void born(Observation& o,Word g,int id) {
        exact=tracks(g);
        if (exact) {serial=id;++o.births;}
    }
    void blank(Observation& o,Word g,int state,int rule,int sign,bool change) {
        if (!exact) return;
        assert(!probe && stage!=1);
        if (stage==2) ++o.no_contact;
        if (stage==3) {
            assert(labels[state]==((rule<<1)|(sign>0)) && old_mode!=rule);
            // Change only the mode, apply the genome's real blank transition.
            int alt=0;
            while (alt<4 && labels[alt]!=(labels[state]^2)) ++alt;
            assert(alt<4 && !eat(g,alt,0));
            alternate=next(g,alt,0);
            probe=true;
            expected=!change;
            ++o.crossed;
        }
        stage=0;
        if (change && before && current && labels[state]==((rule<<1)|(sign>0))) {
            if (!observed) {observed=true;++o.lives;}
            ++o.eligible;
            stage=1;
            old_mode=rule;
        }
        before=current;
        current=false;
    }
    void offer(Observation& o,Word g,int state,int rule,int sign,int cue,
               int gather,int energy,int tick) {
        if (!exact || !cue) return;
        if (!acted) {acted=true;++o.acted;}
        current=current || gather;
        bool good=(sign==cue), right=(bool(gather)==good);
        if (probe) {
            probe=false;
            int other=eat(g,alternate,cue);
            assert(other!=gather && right==expected);
            int gain=(gather-other)*(good?7:-9);
            if (right) {
                ++o.positive; o.pos_take+=gather; o.positive_gain+=gain;
                if (rule) ++o.after_flip; else ++o.after_hold;
                if (!seen) ++o.once;
                else if (!second) {second=true;++o.twice;}
                int directions=seen|(1<<rule);
                if (seen!=3 && directions==3) {
                    ++o.both;
                    completed=tick;
                    if (o.example<0) {
                        o.example=serial;
                        o.example_tick=tick;
                        o.example_genome=g;
                    }
                }
                seen=directions;
            } else {
                ++o.negative; o.neg_take+=gather; o.negative_gain+=gain;
            }
        }
        if (stage==1) {
            ++o.missed;
            o.harmful_first+=gather;
            stage=2;
        }
        if (stage==2) {
            assert(!right);
            if (!gather) return;
            if (energy<=0) {++o.lethal;return;}
            int after=labels[next(g,state,cue)];
            assert(after==(labels[state]^3) && after==(2*rule+(sign>0)));
            ++o.acquired;
            stage=3;
        }
    }
    void divide(Observation& o,int tick) {
        if (!exact) return;
        ++o.divisions;
        if (seen==3) {
            ++o.born_after;
            o.same_tick+=completed==tick;
            if (!parent_after) {parent_after=true;++o.parents_after;}
        }
    }
    void finish(Observation& o,int how) const {
        if (!exact) return;
        if (stage) ++o.ends[stage-1][how];
        if (probe) ++o.ends[3][how];
        if (how==0) ++o.died;
        else if (how==1) ++o.evicted;
        else ++o.alive;
    }
};
