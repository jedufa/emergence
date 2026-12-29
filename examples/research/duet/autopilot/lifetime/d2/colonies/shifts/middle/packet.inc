                // Rate now identifies the ecology. Mode 2 resamples often.
                if (x.next==8) {
                    x.next=0;
                    ++tally.gaps;
                    if (regimes(4)<(enabled==2?2:1)) {
                        ++tally.flips;
                        x.sign=-x.sign;
                    }
                }
                if (!x.next) {
                    for (int i=0;i<8;i++) x.order[i]=i;
                    for (int i=7;i>0;i--) {
                        int k=food(i+1);
                        auto item=x.order[i];
                        x.order[i]=x.order[k];
                        x.order[k]=item;
                    }
                }
                int label=x.order[x.next++];
                bool middle_pays=x.sign>0;
#ifndef EARLY
                int edge=rate==1?2:3;
                int cue=(label>=8-edge)-(label<edge);
                bool good=cue>0 || (!cue && middle_pays);
                if (rate==2 && (label==0 || label==5)) good=!middle_pays;
                int bit=3*x.state+1+cue;
                int gather=(x.g>>bit)&1;
                int net=-1-gather+gather*(good?8:-8);
#else
                constexpr int cues[2][8]={{-1,-1,0,0,0,0,1,1},{-1,-1,-1,0,0,1,1,1}};
                int cue=cues[rate-1][label];
                int good_mask=rate==1 ? (middle_pays?252:192) : (middle_pays?216:225);
                int bit=3*x.state+1+cue;
                int gather=(x.g>>bit)&1;
                int net=gather?((good_mask>>label)&1?6:-10):-1;
#endif
