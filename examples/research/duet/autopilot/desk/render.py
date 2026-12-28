"""Render a portable local review surface from a verified casebook. No network access."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from pathlib import Path
from . import contract

HERE = Path(__file__).resolve().parent


def render(snapshot: dict) -> str:
    """Return one HTML document including the input record, styles and review controls."""
    book = snapshot['book']
    contract.demand(snapshot['revision'] == contract.digest(book), 'casebook digest mismatch')
    contract.demand(book['version'] == 'emergence.casebook/1', 'unsupported casebook version')
    ids = set()
    for item in book['cases']:
        ident = item['id']
        contract.demand(type(ident) is str and re.fullmatch('[a-z0-9-]+', ident)
                        and ident not in ids, 'invalid or duplicate case ID')
        ids.add(ident)
    data = dict(snapshot=snapshot, config=dict(version=contract.VERSION, actions=contract.ACTIONS,
                                                max_groups=contract.MAX_GROUPS, ceiling=contract.CAP))
    # Never place an untrusted closing tag or markup from a measurement into the HTML parser.
    raw = json.dumps(data, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    raw = raw.replace('&', r'\u0026').replace('<', r'\u003c').replace('>', r'\u003e')
    script = (HERE / 'reader.js').read_text(encoding='utf-8')
    contract.demand('</script' not in script.lower(), 'unsafe script delimiter')
    sri = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode('ascii')
    template = (HERE / 'reader.html').read_text(encoding='utf-8')
    for marker in ('@@SCRIPT_HASH@@', '@@PROGRAM@@', '@@SOURCE@@'):
        contract.demand(template.count(marker) == 1, 'reader template mismatch')
    return template.replace('@@SCRIPT_HASH@@', sri).replace('@@PROGRAM@@', script).replace('@@SOURCE@@', raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--book', type=Path, default=HERE / 'example.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() not in {'.html', '.htm'}:
        parser.error('Choose an .html or .htm output')
    if args.out.resolve() in {args.book.resolve(), (HERE / 'reader.html').resolve()}:
        parser.error('Choose an output different from the inputs')
    record = contract.load(args.book)
    page = render(record)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(page.encode('utf-8'))
    print(f"Rendered {len(record['book']['cases'])} cases. Revision {record['revision']}")


if __name__ == '__main__':
    main()
