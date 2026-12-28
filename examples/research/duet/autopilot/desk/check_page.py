"""Verify the frozen book, exact offline page, browser event logic and review exports."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import contract as C
from .render import HERE, render


def check(directory):
    folder = Path(directory)
    book = C.load(folder / 'book.json')
    page = (folder / 'Investigator.html').read_bytes()
    # The campaign writes sorted book JSON. The HTML payload keeps insertion order.
    # Compare canonical content first and render using that validated payload order.
    # No script is run until every byte matches the local trusted renderer.
    payloads = re.findall(rb'<script id="data" type="application/json">(.*?)</script>',page,re.S)
    C.demand(len(payloads)==1, 'Investigator.html differs from the expected page structure')
    ordered = C.decode(payloads[0]).get('snapshot')
    C.demand(C.digest(ordered) == C.digest(book), 'Embedded snapshot differs from the verified book')
    C.demand(page == render(ordered).encode('utf-8'), 'Investigator.html differs from the verified book and renderer')
    node = shutil.which('node')
    C.demand(node is not None, 'Node.js is required for the optional DOM logic checks')
    proc = subprocess.run([node, str(HERE / 'dom_test.js'), '--casebook'], input=page,
                          capture_output=True, timeout=120, check=False)
    C.demand(proc.returncode == 0, 'DOM interaction or evidence export failed. ' +
             proc.stderr.decode('utf-8', 'replace')[:800])
    drafts = C.decode(proc.stdout)
    expected = Counter((c['id'], a) for c in book['book']['cases'] for a in C.ACTIONS)
    actual = Counter()
    for draft in drafts:
        result = C.estimate(book, draft)
        C.demand(result['scheduled'] is False, 'review unexpectedly scheduled work')
        C.demand(result['action'] == draft['action'] and result['groups'] == draft['groups'],
                 'review action or group count changed')
        actual[(draft['case'], draft['action'])] += 1
    C.demand(expected == actual, 'incorrect coverage of cases and review actions')
    return dict(status='passed', revision=book['revision'], page_sha256=hashlib.sha256(page).hexdigest(),
                cases=len(book['book']['cases']), cohorts=len(book['book'].get('cohorts', [])),
                verified_drafts=len(drafts), scheduled=False,
                scope='Exact page bytes, Node DOM logic and Python review contract. Pixel layout untested.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Folder containing book.json and Investigator.html')
    a = parser.parse_args()
    try:
        print(json.dumps(check(a.directory), indent=2))
    except (ValueError, KeyError, TypeError, OSError, subprocess.TimeoutExpired) as exc:
        print('Page verification failed.', exc, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
