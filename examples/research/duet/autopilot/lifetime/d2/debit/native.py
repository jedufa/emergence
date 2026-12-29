"""Reproduce the established receipts before testing actual periodic charges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile

from ..interrupt import native as n

e, check = n.e, n.check
HERE = Path(__file__).resolve().parent
PLAN = '89cd00cade231dd34b56755e225ddfd88bb25495fd7a0e9eac78061bf7595633'
PRIOR = '65f341b06d17525b4d2832d870a7a8a02ccc71e20439fbe6133906728a665984'
PERIODS = (1, 4, 8, 16)
RATES = [(0, 0)]+[(period, off) for period in PERIODS for off in range(period)]
ARMS = ('full', 'one_step')


def prior():
    raw = (n.HERE/'results.json').read_bytes()
    check(e.digest(raw) == PRIOR and e.digest((HERE/'PLAN.md').read_bytes()) == PLAN, 'plan or control')
    return json.loads(raw)


def customize_price(directory):
    source = directory.parent/'upkeep/price.hpp'
    edit = e.opening.replace
    term = 'inline void debit(std::uint8_t* row,int j,int* score) {'
    code = edit(source, source.read_text(), term, '''
int surcharge{}, ordinary{};
inline void debit(std::uint8_t* row,int j,int* score,int due=1) {''')
    code = edit(source, code, '    --e;', '    assert(due==1 || due==2);\n    e-=due;')
    # Count the original bills unchanged. Debit the sum once, including
    # the case where ordinary upkeep alone would reduce energy to zero.
    term = '''#ifndef UPKEEP_DIRECT
                debit(z.w.row,j,scores+kActions*j);
#endif
            }'''
    code = edit(source, code, term, '''
            }
#ifdef UPKEEP_DIRECT
#error This observer requires the pre-choice debit route
#endif
            ordinary=fee[j];
            assert((!surcharge || n==1) && (surcharge==0 || surcharge==1));
            fee[j]+=surcharge;
            if (fee[j]) debit(z.w.row,j,scores+kActions*j,fee[j]);''')
    source.write_text(code)


def build(root, mode, stamps):
    def patch(cu, header, directory, alternate):
        n.base.ref.patch('8')(cu, header, directory, alternate)
        check(e.source_hash(root/mode) == stamps['8_'+mode], 'historical source drift')
        src = directory.parent.parent/'autopilot/lifetime/ecology/probe.cpp'
        edit = e.opening.replace
        token = '#include "../reference/relay.cpp"'
        code = edit(src, src.read_text(), token, (n.HERE/'readout.cpp').read_text())
        src.write_text(code)
        check(e.source_hash(root/mode) == prior()['native']['sources'][mode], 'control source drift')
        customize_price(directory)
        token = 'namespace interrupt {'
        code = edit(src, code, token, (HERE/'charges.hpp').read_text()+'\n'+token)
        token = '        decision(*z,*w,env,j,scent,good);'
        code = edit(src, code, token, '''
        upkeep::surcharge=pricing::period &&
            (phase*(16+gap)+t)%pricing::period==pricing::offset;
''' + token + '''
        if (pricing::period) {
            assert(gate::fee[j]==upkeep::ordinary+upkeep::surcharge);
            std::cout<<"fee "<<upkeep::ordinary<<' '<<upkeep::surcharge<<'\\n';
        }
        upkeep::surcharge=0;''')
        check(code.rstrip().endswith('}'), 'entry wrapper')
        src.write_text(code.rstrip()[:-1]+(HERE/'repeat.inc').read_text()+'\n}\n')
    return e.opening.build(root, mode, e.HERE/'probe.cpp', customize=patch)


def collect(exe, archive, reference):
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        path = Path(tmp)/'frame'
        packet = n.message(archive)
        signs = packet.split()[8:]
        check(len(signs) == 194, 'two control schedules')
        child = subprocess.run([exe, path], input=packet+b' '.join(signs)+b'\n',
                               capture_output=True, timeout=360)
        check(child.returncode == 0, 'periodic debit failed')
        hashes = [e.digest(path.with_suffix(k).read_bytes()) for k in ('.entry', '.entry.prior')]
        original, marker, observations = child.stdout.partition(b'charges\n')
        check((' '.join(hashes)+'\n').encode()+original == reference, 'zero fee changed the original')
        check(bool(marker) == bool(observations) == (b'\nentry ' in reference), 'exposure mismatch')
        return observations


def baseline(folder):
    folder = n.base.private(folder)
    meta, inputs = n.read(folder)
    check(meta == prior()['native'], 'wrong uncharged reference')
    records = [(folder/f'{i}.trace').read_bytes() for i in range(len(inputs))]
    check(e.digest(b''.join(records)) == meta['transcript_sha256'], 'prior bytes changed')
    return inputs, records


def receipt(sources, transcript):
    check(set(sources) == {'main', 'alt'} and len(set(sources.values())) == 2, 'two builds')
    check(all(len(bytes.fromhex(value)) == 32 for value in (transcript, *sources.values())),
          'incomplete digests')
    return dict(plan_sha256=PLAN, control_sha256=PRIOR, sources=sources, transcript_sha256=transcript)


def observe(control, work, workers=2):
    work = n.base.private(work, True)
    check(1 <= workers <= 4, 'worker count')
    inputs, records = baseline(control)
    archives, stamps = n.base.anchors()
    check(archives == [v[0] for v in inputs], 'entry order')
    sources, first = {}, []
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            exe = build(Path(tmp), mode, stamps)
            sources[mode] = e.source_hash(exe)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                tasks = pool.map(lambda row, ref: collect(exe, row, ref), archives, records)
                for i, raw in enumerate(tasks):
                    if mode == 'main':
                        first.append(raw)
                        n.base.write(work/f'{i}.gz', gzip.compress(raw, compresslevel=1, mtime=0))
                    else:
                        check(raw == first[i], 'charged build disagreement')
                    print(mode, i+1, 'of', len(archives), 'verified', flush=True)
    n.base.write(work/'receipt.json', e.emit(receipt(sources, e.digest(b''.join(first)))))


def read(control, work):
    work = n.base.private(work)
    inputs, _ = baseline(control)
    def load(name):
        path = work/name
        check(path.is_file() and not path.is_symlink() and path.stat().st_uid == os.getuid()
              and not path.stat().st_mode & 0o077, 'missing private file')
        return path.read_bytes()
    records = [gzip.decompress(load(f'{i}.gz')) for i in range(len(inputs))]
    raw = load('receipt.json')
    meta = receipt(json.loads(raw)['sources'], e.digest(b''.join(records)))
    check(raw == e.emit(meta), 'transcript drift')
    return meta, zip(inputs, records, strict=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--control', type=Path, required=True, help='uncharged interruption traces')
    cli.add_argument('--work', type=Path, required=True, help='fresh private external folder')
    cli.add_argument('--workers', type=int, default=2)
    args = cli.parse_args()
    observe(args.control, args.work, args.workers)
