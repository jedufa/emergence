# Release checks for How memory evolved

The [results and next experiments](OPPORTUNITY.md) were frozen in
[173a1b85ea3a8fb07aa982a2d1aec265e712efcb](https://github.com/jedufa/emergence/commit/173a1b85ea3a8fb07aa982a2d1aec265e712efcb).
This note records checks **after** building that revision. It adds
no observations or new simulation conditions.

## Deliverables

The archive contains both other files. The following SHA-256 values
refer to the delivered byte streams. Zipping the same files again
with different metadata can change the archive hash.

```text
7c47363cf5582cbcd1fad9ca413b385c9d9ca0204c43a3d0b8829e0116b66393  Emergence_How_Memory_Evolved_Evidence.zip
803bf17c565e570c69987d5ee45f9bbb9ee4e386d4ab25ed7d2b53ed1e849670  Emergence_How_Memory_Evolved.pdf
5c77633ce25fa8ced07952fd1b1cedfe5c856ebb7c5f13b4859d8ac1ae0ea584  Emergence_Two_Beginnings.html
```

The archive is 98,917,870 bytes. Extract to a new directory. Its 2,096
files include SHA256SUMS with 2,095 entries and COMMITS.txt with the
57 revisions since 6180c5a through the frozen source. The [measurement
receipt](OPPORTUNITY_MEASUREMENTS.json) records 1,199 data files and
the totals per panel. No private machine paths are required to run it.

## What was rerun

The following checks passed from an independent extraction. The full
verifier checks data and recomputes analyses without resimulating
all populations. The two standalone runs below do simulate from zero.
Tested on x86-64 Linux, Python 3.12.16 and GCC 14.2.0. The optional
JavaScript check used Node 24.24.0.

```bash
e=source/examples/research/duet/experience
python3 -BS verify.py --full
python3 -BS run_one.py --out single
python3 -BS "$e/origin_link/native_check.py" single/raw data/origin_link/all
python3 -BS "$e/headroom/replay.py" --arm blank --index 22
node "$e/cockpit/check.cjs" Emergence_Two_Beginnings.html
```

* Seed 4130827752 ended at 72,000 with 508 living, 488 aligned and
  204,175 births. A separate native implementation reconstructed all
  cells over 28 windows and three periods. A separate run with
  `--alternate` also matched. A build with GCC's undefined-behavior
  sanitizer completed the same ten tables and printed the same results.
* Seed 4140601961, the selected blank-growth case, matched all 28
  windows and ended with 512 agents. The replay digest was
  `b1cbf64880c3375cb9797add9500307c87944370d87b2a3c49600676cf754085`.
* The recorded boards, stepping, playback, selection, ancestry,
  census and calculator passed the Node check. Canvas drawings were
  inspected. Layout in a real browser was not verified. The HTML
  regeneration matched the archived file. With ReportLab and DejaVu
  fonts installed, `python3 -B draw.py` reproduced the 17-page guide
  byte for byte on this host.
* The experience tests passed 309 cases and 143 subtests, with one
  warning in the external pytest plugin. The representative CPU gate
  on Python 3.14.11 passed 398, skipped one raw-evidence check, and
  excluded its two historical sentinels. Three expected failures
  reference an unavailable native ACS artifact. They never reached
  their semantic assertions. The working-tree privacy check passed.
  These checks do not certify every backend or the full Git history.

## Compare the two original recordings

The archive stores zlib-compressed events and states. Compare the
fresh recordings with the decompressed bytes, without depending on
a particular compression level. After the above commands run

```bash
python3 -BS - <<'PY'
from pathlib import Path
import hashlib
import zlib

for name in ("events.bin", "states.bin"):
    original = zlib.decompress(Path("data/origin_link/raw", name + ".z").read_bytes())
    replayed = Path("single/raw", name).read_bytes()
    if replayed != original:
        raise ValueError(f"Different recording for {name}")
    print(name, len(replayed), hashlib.sha256(replayed).hexdigest())
PY
```

| Stream | Bytes | SHA-256 of uncompressed data |
| --- | ---: | --- |
| events.bin | 19,588,704 | `f9e5452ef658ea784fb8cddeb0e07f039e71abfbbd4cccfd00f75151bb89f73c` |
| states.bin | 9,383,504 | `af8b21d860345a49a341125e22eba5a999b52c017b5ca12a3b010ab339a47e8a` |

We also checked the **entire pair of uncompressed streams** in a second
build with address and undefined-behavior checks active. Both matched
byte for byte. To repeat that run on the reference GCC toolchain,
append `-fsanitize=address,undefined -fno-sanitize-recover=all
-fno-omit-frame-pointer -no-pie` to the disposable g++ build command
in `opening/run.py` in a scratch copy. Set `ASAN_OPTIONS=detect_leaks=0`
and use a fresh output directory for the same comparison.

An initial attempt reached the final recording and then exited when
LeakSanitizer reported that it could not run under process tracing.
The successful retry disabled only leak detection. **Memory leaks
were not assessed.** These replay checks apply to the selected host
history and compiler, with no cross-platform determinism claim.
