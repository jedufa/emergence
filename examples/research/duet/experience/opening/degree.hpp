// The stationary rule is applied only at mate choice, after moves and deaths.
// The held counts are discarded each reporting interval, except first_allowed.
namespace gate {
unsigned degree[512]{};
long first_allowed{};
struct Proximity {
    long ready[5]{},paid[5]{};
    long potential{},admitted{},mutual{},rest_pairs{},rest_mutual{};
    void emit() const {
        std::cout<<first_allowed<<',';
        for (auto v:ready) std::cout<<v<<',';
        for (auto v:paid) std::cout<<v<<',';
        for (auto v:{potential,admitted,mutual,rest_pairs,rest_mutual}) std::cout<<v<<',';
    }
} proximity;

inline bool allowed(int act,int j) {
    return act==0 || (act==5 && degree[j]<=ceiling);
}

template<class Get>
void prepare(const std::uint8_t*,Get,int);
bool direct(const std::uint8_t*,int,int);
}
