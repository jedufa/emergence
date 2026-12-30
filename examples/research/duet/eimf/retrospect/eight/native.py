"""Reproduce the exception drivers and their read-only eight-row observer."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
CASE = 9300249
PINS = {
    "fixtures/original0.cpp": "4a8eca655c8b09afdd879cae1561e86b4f2ea2ea920fda5af026c87447096da7",
    "fixtures/rules.json": "01c25c55ba98a1935b06503f4dfeec8981c2e4d9c752fc55892ff76171579927",
    "fixtures/census.sha256": "0eb8fbab3782effd5f68c65d789637d094841c5642ecaf1edb83904d2c02df2a",
    "fixtures/9300249.txt": "0d9ddd801cce4f10e15a7a95945687334835aeb61a560a6fcf09d2ff68dde07e",
    "scan.hpp": "bf46316305ca040b73b630fe229dc88b572890fd27c12c549a881856e76a5e35",
}
REPEAT_SHA = "ed8afd5d218e77c63e9c070b295ba926f47606861467250fcc6763e844ba42b6"


class Unavailable(Exception):
    """No historical inference can be made from an incomplete replay."""


def require(ok, reason="PARITY_FAILED"):
    if not ok:
        raise Unavailable(reason)


def _read(name):
    data = (ROOT / name).read_bytes()
    require(sha256(data).hexdigest() == PINS[name], "DIGEST_MISMATCH")
    return data.decode("ascii")


def pins():
    return {int(name[:-4]): digest for digest, name in
            (row.split() for row in _read("fixtures/census.sha256").splitlines())}


def rules():
    return sorted(json.loads(_read("fixtures/rules.json")), key=lambda r: (r["mask"], r["guess"]))


def _header(tables):
    tasks = []
    for rec in tables:
        start, *rest = rec["rows"]
        actions = [row[0][0] + 4 * row[2][0] for row in rest]
        tasks.append([rec["mask"], rec["guess"], [q for _, q in start], actions,
                      [[q for _, q in row] for row in rest]])
    min_a, min_b = (min(t[3].count(x) for t in tasks) for x in (1, 4))
    body = json.dumps(tasks).replace("[", "{").replace("]", "}")
    return (f"constexpr int minA={min_a}, minB={min_b};\n"
            f"constexpr Label tasks[68]={body};\n")


def _driver(repeat):
    original = _read("fixtures/original0.cpp")
    if repeat:
        original = "#define SPLIT\n" + original
        require(sha256(original.encode()).hexdigest() == REPEAT_SHA, "DIGEST_MISMATCH")
    warm, branch = original.split("void branch(")
    for needle, patch in (
        ("auto initial=stored(pop);", "Observer ob; for(int j=0;j<N;++j)ob.init(j,pop[j]); auto initial=stored(pop);"),
        ("kids.clear();", "kids.clear();ob.used=0;"),
        ("int cue=0, paid=x.sign;", "bool first=x.first;int cue=0, paid=x.sign;"),
        ("x.energy+=net;", "if(ob.slots[j].gain)ob.expose(j,x,cue,net,first,tick+1); x.energy+=net;"),
        ("++a.died;", "++a.died;ob.leave(j,tick+1,1);"),
        ("auto g=x.g;", "auto g=x.g;bool edit=false;"),
        ("a.edits+=g.flip(mut(168));", "edit=g.flip(mut(168));a.edits+=edit;"),
        ("kids.push_back({g,", "ob.add(j,g,x.g,tick+1,edit); kids.push_back({g,"),
        ("for(const auto& child:kids)", "int which=0;for(const auto& child:kids)"),
        ("pop[slot]=child;", "ob.place(slot,which++,tick+1);pop[slot]=child;"),
        ("std::cout<<'\\n';", "std::cout<<'\\n'; if(cut==262144)ob.report(id,noise,chosen,pop);"),
    ):
        require(branch.count(needle) == 1, "UNSUPPORTED_MODEL")
        branch = branch.replace(needle, patch)
    return warm + _read("scan.hpp") + "\nvoid branch(" + branch


def compile_at(root, tables, repeat, instrument=None):
    source_text = _driver(repeat)
    if instrument:
        source_text = instrument(source_text)
    program = source_text.encode()
    header = _header(tables).encode()
    (root / "rules.hpp").write_bytes(header)
    source = root / "scan.cpp"
    source.write_bytes(program)
    binary = root / "scan"
    flags = ["-DEARLY"] if repeat else []
    subprocess.run(["c++", "-std=c++17", "-O3", *flags, source, "-o", binary],
                   check=True, timeout=180, capture_output=True)
    return binary, sha256(program + header).hexdigest()


def run(pool, tables):
    expected = pins()
    require(type(pool) is int and pool in expected, "OUT_OF_SCOPE")
    repeat = pool >= 9300000
    with TemporaryDirectory(prefix="eight-") as directory:
        binary, digest = compile_at(Path(directory), tables, repeat)
        data = subprocess.run([binary, str(pool), str(pool + 1)], check=True,
                              timeout=180, capture_output=True).stdout
    return decode(pool, data, expected, digest)


def decode(pool, data, expected, instrumented):
    repeat = pool >= 9300000
    rows = data.splitlines(keepends=True)
    records = [r for r in rows if r.startswith((b"G ", b"H "))]
    census = [r for r in rows if not r.startswith((b"G ", b"H "))]
    digest = sha256(b"".join(census)).hexdigest()
    require(len(census) == 9 and digest == expected[pool])
    if pool == CASE:
        require(b"".join(census) == _read("fixtures/9300249.txt").encode())
    evidence = dict(pool=pool, census_rows_matched=9, census_sha256=digest,
                    source_sha256=REPEAT_SHA if repeat else PINS["fixtures/original0.cpp"],
                    instrumented_sha256=instrumented,
                    rules_sha256=PINS["fixtures/rules.json"], early=repeat)
    return evidence, [r.decode().split() for r in census], [r.decode().split() for r in records]
