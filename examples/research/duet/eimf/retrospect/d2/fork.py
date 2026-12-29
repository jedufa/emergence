"""One fixed D2 displacement, its matched parent-copy and two local state swaps."""

from collections import namedtuple
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .replay import BASE, CASE, CASE_SHA, SOURCE_SHA, Unavailable, _inputs


PINS = {
    "capture.cpp": "d507418be09aff1df3dd480c06d8c8dcae1d817d9a2d0253bdc84290494b8708",
    "source.hpp": "a99964ce386aacf1e927ef81b6c55b9595f9e55b1abcf69ef1a5d35b25317f94",
}
HISTORY = "7a53b0ff339cae884a09c3f3ca276c8484fcee68a65e556a86658165c78094df"
ACTIONS = "3b674d5af9e82f819ccf7122d6b3756c6a25a4c536c72eb2d59ba05d36ef1766"
ARMS = ("original", "slot140", "slot140_parent", "slot140_swap", "slot140_parent_swap")
DATE, UPDATE, CHOICE, FINAL = 50427, 50593, 50599, 65536
SCHEMA = ("arm tick elapsed live kin_including_focal kin_exact uninterrupted_exact total_exact "
          "focal_alive focal_direct_births focal_end_tick focal_removal births deaths displacements")
Row = namedtuple("Row", "tick slot serial mother born sign rule energy cue gap word before gather net after")


def _check(ok, reason):
    if not ok:
        raise Unavailable("PARITY_FAILED", reason)


def _instrument(code):
    """Patch one pinned capture driver. The same executable handles all five arms."""
    def edit(site, change):
        nonlocal code
        _check(code.count(site) == 1, "unexpected instrumentation site")
        code = code.replace(site, change)

    edit("struct Life {", """int mode, hits=0, swaps=0;
bool intervene=false;
struct Life {""")
    edit("    // end: zero", """    int direct=0, mother=0;
    bool kin=false, chain=false;
    // end: zero""")
    edit("                lives.push_back({tick});", """                ++mom.direct;
                if (child==focal) {
                    assert(child==151943 && tick==50427 && parent==151643 && exact(g) && !exact(x.g));
                    assert((g^x.g)==(Word(1)<<53));
                    if (mode==2) queue.back().cell.g=x.g;
                }
                Life row{tick};
                row.mother=resident[j];
                row.kin=(child==focal || mom.kin);
                row.chain=(child==focal || mom.chain) && exact(queue.back().cell.g);
                lives.push_back(row);""")
    edit("                    dest=space(N);", r"""                    dest=space(N);
                    if (baby.id==151944) {
                        ++hits;
                        assert(tick==50427 && dest==12 && resident[12]==151943 && focal==151943);
                        // Fingerprint the next draws on copies of the six engines.
                        std::cerr << "prefix " << resident[140];
                        for(auto rng : {init,food,space,mutate,signs,regimes}) std::cerr << ' ' << rng.core();
                        std::cerr << '\n';
                        if (mode) dest=140;
                    }""")
    edit("            live=N-int(free.size());", r"""            live=N-int(free.size());
            if (intervene && tick==50599) return;
            if (tick>=50427 && (tick==50428 || (tick-50427)%128==0 || tick==65536)) {
                assert(hits==1 && focal==151943);
                int kin=0, ks=0, chain=0, all=0, alive=0, total=0;
                for(int pos=0;pos<N;++pos) {
                    if(pop[pos].energy<=0) continue;
                    ++total;
                    const auto& item=lives[resident[pos]];
                    bool tracker=exact(pop[pos].g);
                    kin+=item.kin;
                    ks+=item.kin && tracker;
                    chain+=item.chain;
                    all+=tracker;
                    alive+=resident[pos]==focal;
                }
                const auto& f=lives[focal];
                assert(chain<=ks && ks<=all && ks<=kin && total==live && bool(alive)==(f.end==0));
                std::cerr << tick << ' ' << tick-50427 << ' ' << live << ' ' << kin << ' ' << ks
                          << ' ' << chain << ' ' << all << ' ' << alive << ' ' << f.direct
                          << ' ' << f.end << ' ' << f.removal << ' ' << tally.born
                          << ' ' << tally.died << ' ' << tally.replaced << '\n';
            }""")
    edit("                x.energy+=net;", r"""                const int old=x.state;
                auto observe=[&](int after){
                    if (!mode || tick<=50427 || tick>50599) return;
                    auto& life=lives[resident[j]];
                    std::cout << "D " << tick << ' ' << j << ' ' << resident[j] << ' ' << life.mother
                              << ' ' << life.born << ' ' << x.sign << ' ' << x.rule << ' ' << x.energy-net
                              << ' ' << cue << ' ' << x.gap << ' ' << x.g << ' ' << old
                              << ' ' << gather << ' ' << net << ' ' << after << '\n';
                };
                x.energy+=net;""")
    edit("                    ++tally.died;", "                    observe(-1); ++tally.died;")
    edit("                x.state=transition(x.g,bit,net>0);", """                x.state=transition(x.g,bit,net>0);
                if(intervene && tick==50593 && resident[j]==152446) {
                    assert(old==3 && cue==0 && x.state==(mode==1?3:1));
                    x.state^=2;
                    ++swaps;
                }
                observe(x.state);""")
    edit("    for (int i=1; i<argc; ++i) capture(std::stoi(argv[i]));", """    assert(argc==2);
    std::ios::sync_with_stdio(false);
    mode=std::stoi(argv[1]);
    intervene=(mode>2);
    if(intervene) mode-=2;
    capture(7000984);
    assert(hits==1 && swaps==int(intervene));""")
    return code


def _compile(work, name, source):
    binary = work / name
    subprocess.run(["c++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                    "-I", work, "-x", "c++", "-", "-o", binary],
                   input=source.encode(), timeout=180, check=True, capture_output=True)
    return binary


def _replay(work):
    sim, ledger, _ = _inputs(CASE, None)
    (work / "sim.cpp").write_bytes(sim.encode())
    for name, pin in PINS.items():
        data = (BASE / "fixtures" / name).read_bytes()
        _check(sha256(data).hexdigest() == pin, "source digest mismatch")
        (work / name).write_bytes(data)
    original = (work / "capture.cpp").read_text(encoding="ascii")
    base = subprocess.run([_compile(work, "base", original), str(CASE)],
                          capture_output=True, check=True, timeout=180).stdout
    _check(base.splitlines(keepends=True)[:3] == ledger, "archive replay mismatch")
    source = _instrument(original)
    binary = _compile(work, "fork", source)
    prefix = None
    stamps = sorted(set(range(DATE, FINAL + 1, 128)) | {DATE + 1, FINAL})
    series, branches = [], []
    for mode, arm in enumerate(ARMS):
        run = subprocess.run([binary, str(mode)], capture_output=True, check=True, timeout=180)
        if not mode:
            _check(run.stdout == base, "instrumentation changed historical output")
        lines = run.stdout.splitlines(keepends=True)
        _check(lines[:2] == ledger[:2], "pre-intervention mismatch")
        sig, *raw = run.stderr.decode().splitlines()
        _check(sig.startswith("prefix 151013 ") and (prefix is None or sig == prefix),
               "changed occupant or random stream at fork")
        prefix = sig
        if mode < 3:
            rows = [list(map(int, row.split())) for row in raw]
            _check([r[0] for r in rows] == stamps and
                   all(len(r) + 1 == len(SCHEMA.split()) for r in rows), "time-series coverage")
            _check(rows[0][3:7] == [[0, 0, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]][mode], "placement")
            series.extend([arm, *r] for r in rows)
        if mode:
            branches.append(_trace(lines, mode))
    return series, branches, sha256(source.encode()).hexdigest()


def _trace(lines, mode):
    records = [Row(*map(int, line.split()[1:])) for line in lines if line.startswith(b"D ")]
    _check(len(records) == 44030, "unexpected decision coverage")
    for r in records:
        bit = 3 * r.before + 1 + r.cue
        eat = r.word >> bit & 1
        net = -1 - eat + eat * (8 if r.sign == r.cue else -8)
        nxt = (r.word >> (12 + 4*bit + 2*int(net > 0))) & 3 if r.energy + net > 0 else -1
        if mode > 2 and r.tick == UPDATE and r.serial == 152446:
            nxt ^= 2
        _check((eat, net, nxt) == (r.gather, r.net, r.after), "action reconstruction")
    return records


def _csv_digest(columns, rows):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return sha256(stream.getvalue().encode()).hexdigest()


def _summarize(series, branches, digest):
    mutant, parent, disrupted, restored = branches
    for group in zip(*branches, strict=True):
        _check(len({r[:10] for r in group}) == 1, "different exposures or population order")
        _check({r.word ^ group[0].word for r in group} <= {0, 1 << 53}, "unanticipated edit")
    choices = [(x.tick, x.serial) for x, y in zip(mutant, parent) if x.gather != y.gather]
    states = [(x.tick, x.serial) for x, y in zip(mutant, parent) if x.after != y.after]
    _check(choices == [(CHOICE, 152446)], "first or concurrent action differs")
    _check(states == [(t, 152446) for t in range(UPDATE, CHOICE)], "unexpected state change")
    _check(all(x.gather == y.gather for x, y in zip(mutant, restored)), "parent-copy rescue")
    _check(all(x.gather == y.gather for x, y in zip(parent, disrupted)), "mutant disruption")
    family = {r.serial: (r.mother, r.born) for r in mutant}
    line = [151943, 152271, 152446]
    _check([family[k] for k in line] == [(151643, DATE), (151943, 50524), (152271, 50570)],
           "unexpected grandchild lineage")

    window = [[arm, *r] for arm, branch in zip(ARMS[1:], branches) for r in branch
              if r.serial == 152446 and r.tick >= UPDATE]
    _check(_csv_digest(SCHEMA.split(), series) == HISTORY, "history digest mismatch")
    _check(_csv_digest(["arm", *Row._fields], window) == ACTIONS, "action digest mismatch")
    ends = [dict(zip(SCHEMA.split(), row)) for row in series if row[1] == FINAL]
    observations = [[Row(*row[1:]) for row in window if row[0] == arm] for arm in ARMS[1:]]
    focal = observations[0][-1]
    episode = "".join("." if r.cue == 0 else
                      ("A" if r.sign == -1 else "a") if r.cue == -1 else
                      ("B" if r.sign == 1 else "b") for r in observations[0])
    outcomes = []
    for arm, focus in zip(ARMS[1:], observations):
        last = focus[-1]
        outcomes.append(dict(arm=arm, states_after=[r.after for r in focus],
                             gather=last.gather, net=last.net, energy_after=last.energy + last.net))
    return dict(
        status="COMPLETE", scope="selected_displacement_fixed_draws",
        evidence=dict(pool=CASE, source_sha256=SOURCE_SHA, capture_sha256=PINS,
                      ledger_sha256=CASE_SHA, census_rows_matched=3, instrumented_sha256=digest,
                      endpoints_and_series_sha256=HISTORY, first_action_sha256=ACTIONS,
                      records_per_trajectory=len(series) // 3, aligned_decisions_per_arm=len(mutant)),
        placement=dict(tick=DATE, incoming=151944, original_slot=12, alternate_slot=140,
                       alternative_resident=151013, focal=151943, parent=151643, edited_bit=53),
        lineage=[dict(serial=i, parent=family[i][0], born=family[i][1]) for i in line],
        first_difference=dict(serial=focal.serial, slot=focal.slot, state_tick=states[0][0],
                              action_tick=choices[0][0], episode=episode,
                              energy_before=focal.energy, cue=focal.cue, paying_sign=focal.sign,
                              local_energy_difference=outcomes[0]["net"] - outcomes[1]["net"],
                              arms=outcomes),
        final_censuses=ends,
    )


def build():
    """Reconstruct only the single selected placement contrast and its two local controls."""
    try:
        with TemporaryDirectory(prefix="d2-fork-") as work:
            result = _replay(Path(work))
        return _summarize(*result)
    except Unavailable as exc:
        reason, detail = exc.args
        return dict(status="UNKNOWN", pool=CASE, reason=reason, detail=detail)
    except (OSError, subprocess.SubprocessError):
        return dict(status="UNKNOWN", pool=CASE, reason="UNAVAILABLE_INPUT_OR_CXX17")
