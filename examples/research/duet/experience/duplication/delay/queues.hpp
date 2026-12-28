// Included inside Circuit only in the isolated delay build.
// One queue per expressed, delayed physical site. Unused padding is inaccessible.
using Timing = std::array<unsigned char, length(6)>;
Timing lag{};
int slots{};
bool enabled{};
int queue[length(6)][2]{};

void clear_timing() {
    lag.fill(0);
    slots=0;
    enabled=false;
    for (auto& pair:queue) pair[0]=pair[1]=0;
}

int transmit(int site,int source) {
    const int d=lag[site];
    if (!d) return source;
    assert(d<=2);
    int prior=queue[site][d-1];
    if (d==2) queue[site][1]=queue[site][0];
    queue[site][0]=source;
    return enabled ? prior : source;
}

void advance(int x,int bound,int aux) {
    if (!slots) return step(x,bound,aux);
    int next[6];
    for (int i=0;i<size();++i) {
        const auto& u=units[i];
        int value=u.sense*transmit(input(i),x)+u.extra_sense*transmit(rank(i),aux);
        for (int k=u.begin;k<u.end;++k) {
            const auto& edge=edges[k];
            value+=edge.weight*transmit(link(i,edge.from),h[edge.from]);
        }
        next[i]=clamp_int(value,-bound,bound);
    }
    std::copy_n(next,size(),h.data());
}
