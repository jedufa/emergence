// Private to one single-threaded CPU worker. A successful cancellation consumes
// no site, energy or slot. The next ID is chosen explicitly by the request.
#include <cstdint>
#include <cassert>
namespace witness_gate {
enum Operation { trace, sham, cancel, reserve, extra };
struct Birth {
    int tick{},uid{},a{},b{},site{},energy_a{},energy_b{};
    bool operator==(const Birth&) const = default;
};
struct Intervention {
    int op{};
    Birth target{};
    bool hit{},committed{};
    int after_a{},after_b{},next_id{};
    bool drop() const { return op==cancel || op==reserve; }
    bool match(std::uint64_t tick,std::uint64_t uid,std::uint64_t a,std::uint64_t b,
               int site,int ea,int eb) {
        if(op==trace || hit || tick+1!=57600u+unsigned(target.tick) || uid!=unsigned(target.uid))
            return false;
        // A canceled ID can be reused by an unrelated mating in the same tick.
        if(target!=Birth{target.tick,int(uid),int(a),int(b),site,ea,eb}) return false;
        hit=true;
        return true;
    }
};
static Intervention request;
}
