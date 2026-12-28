"""Portable, read-only views over public sources. No actor state or index required."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from collections import defaultdict, deque

ROOT = Path(__file__).resolve().parents[2]
HANDOFF = "CHATGPT_HANDOFF.md"
ROADMAP = "ROADMAP.md"
SOURCE = (".py", ".h", ".hpp", ".cpp", ".cu", ".cuh", ".cc", ".c")
LIMITS = re.compile(r"\b(limitations?|inconclusive|unpriced|uncertain|failed|contradict\w*|"
                    r"revers\w+|missed|no effect|not significant|does not|counterexample\w*)\b", re.I)


def git(root, *args):
    try:
        p = subprocess.run(["git", "-C", str(root), *args], capture_output=True, timeout=30)
    except FileNotFoundError:
        return None
    return p.stdout.decode("utf8") if p.returncode == 0 else None


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Catalog:
    """Only indexed regular files below root. No traversal of untracked archives."""
    def __init__(self, root):
        self.root = Path(root).resolve()
        manifest = self.root / "SOURCE_MANIFEST.json"
        if manifest.is_symlink():
            raise ValueError("manifest must be local")
        records = json.loads(manifest.read_bytes())["files"] if manifest.exists() else []
        self.hashes = {r["path"]: r["sha256"] for r in records}
        tracked = git(self.root, "ls-files", "-z") if (self.root/".git").exists() else None
        self.names = sorted(filter(None, tracked.split("\0"))) if tracked is not None else sorted(self.hashes)
        if not self.names:
            raise ValueError("expected a Git checkout or SOURCE_MANIFEST.json")
        self.unavailable = []

    def data(self, name):
        path = self.root / name
        if not path.is_file() or path.resolve() != path or self.root not in path.parents:
            self.unavailable.append(name)
            return b""
        return path.read_bytes()

    def status(self, name, data):
        expected = self.hashes.get(name)
        return ("unlisted" if expected is None else
                "matches" if digest(data) == expected else "changed")


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def clip(text, size=230):
    text = " ".join(text.split())
    return text if len(text) <= size else text[:size-1] + "…"


def locate(cat, query, limit, full):
    """Match complete terms in paragraphs, CSV rows and paths. Keep caveats visible."""
    tokens = set(words(query))
    if not tokens:
        raise ValueError("supply a topic or evidence identifier")
    phrase = re.compile(r"(?<![a-z0-9])" + r"[\s_-]+".join(words(query)) + r"(?![a-z0-9])", re.I)
    hits, limits = [], []
    for path in cat.names:
        if not path.endswith((".md", ".csv")):
            continue
        data = cat.data(path)
        text = data.decode("utf8", errors="replace")
        if path == HANDOFF:
            text = current(text)
        terms = tokens - set(words(path))
        if not all(t in text.lower() for t in terms):
            continue
        candidates, warnings = [], []
        paragraphs = re.finditer(r"[^\n]+" if path.endswith(".csv") else r"\S[^\n]*(?:\n[^\n]+)*", text)
        for match in paragraphs:
            paragraph = match.group()
            normalized = " ".join(paragraph.lower().split())
            if LIMITS.search(paragraph):
                warnings.append((match.start(), paragraph))
            if not all(t in normalized for t in terms):
                continue
            matched = set(words(paragraph))
            if not terms.issubset(matched):
                continue
            score = 5 * bool(phrase.search(normalized)) + len(tokens & matched)
            score += 2 * bool(re.search(r"\d", paragraph)) + 2 * path.endswith(("DISCOVERY.md", "RESULTS.md"))
            score -= int(path == HANDOFF)
            candidates.append((-score, match.start(), paragraph))
        if not candidates:
            continue
        state = cat.status(path, data)

        def item(offset, paragraph, warning=False):
            line = text.count("\n", 0, offset) + 1
            # Keep the pointer on the line carrying the match, including
            # within a multiline paragraph or a table with many different arms.
            rows = paragraph.splitlines()
            anchor = LIMITS if warning else phrase
            at = next((i for i, row in enumerate(rows) if anchor.search(row)), None)
            if at is None:
                at = max(range(len(rows)), key=lambda i: len(set(words(rows[i])) & terms))
            line += at
            if paragraph.startswith("|") and at:
                normalized = rows[0] + " " + rows[at]
            else:
                normalized = " ".join(rows[max(0, at-1):])
            found = anchor.search(normalized)
            width = 900 if full else 245
            start = max(0, found.start()-width//3) if found else 0
            if start:
                normalized = "…" + normalized[start:]
            r = dict(at=f"{path}:{line}", excerpt=clip(normalized, width), manifest=state)
            if path.endswith(".csv"):
                r["columns"] = clip(text.partition("\n")[0])
            return r

        rank, pos, chunk = min(candidates)
        hits.append((rank, path, item(pos, chunk)))
        if warnings:
            off, paragraph = min(warnings, key=lambda x: (-len(tokens & set(words(x[1]))), abs(x[0]-pos)))
            limits.append((rank, path, item(off, paragraph, warning=True)))
    entries = [r for _, _, r in sorted(hits)[:limit]]
    return dict(topic=query, matches=len(hits), evidence=entries,
                possible_limits=[r for _, _, r in sorted(limits) if r not in entries][:min(limit, 2)],
                unavailable=cat.unavailable[:limit], unavailable_count=len(cat.unavailable),
                scope="Public Markdown and CSV. Ranked text matches, one per file. Private evidence and unrecorded conflicts unknown.")


def evidence(args):
    cat = Catalog(ROOT)
    if args.read:
        if args.query:
            raise ValueError("choose a query or --read")
        path, _, line = args.read.rpartition(":")
        if path not in cat.names or not line.isdecimal() or not path.endswith(SOURCE+(".md", ".csv")):
            raise ValueError("expected an indexed file:line")
        data = cat.data(path)
        lines = data.decode("utf8", errors="replace").splitlines()
        offset = int(line)-1
        if not 0 <= offset < len(lines):
            raise ValueError("source or line unavailable")
        return dict(at=args.read, sha256=digest(data), manifest=cat.status(path, data),
                    lines=lines[offset:offset+args.limit], total_lines=len(lines))
    return locate(cat, args.query or "", args.limit, args.full)


def current(text):
    return re.split(r"(?m)^(?:The sections below are historical records|## Historical instruction|## Previous (?:live |CPU )?handoff|# Earlier handoff)", text)[0]


def delta(root, since, limit):
    commit = git(root, "rev-parse", "--verify", "--end-of-options", since+"^{commit}")
    if not commit:
        raise ValueError("previous commit unavailable in this checkout")
    changed = git(root, "diff", "--name-only", "-z", commit.strip(), "HEAD", "--")
    if changed is None:
        raise ValueError("cannot compare revisions")
    paths = sorted(filter(None, changed.split("\0")), key=lambda p: (p.endswith(("MANIFEST.in", "SOURCE_MANIFEST.json")), p))
    return dict(since=commit.strip(), changed_count=len(paths), changed=paths[:limit])


def resume(args):
    cat = Catalog(ROOT)
    if HANDOFF not in cat.names:
        raise ValueError("no indexed handoff")
    data = cat.data(HANDOFF)
    live = current(data.decode("utf8"))
    if not live.strip():
        raise ValueError("no current handoff")
    head = (git(cat.root, "rev-parse", "HEAD") or "").strip() if (cat.root/".git").exists() else ""
    topic, note, since = args.topic, args.note, args.since
    previous = None
    if args.restore:
        if topic or note or since:
            raise ValueError("restore reads the original topic, note and revision")
        saved = json.loads(args.restore.read_bytes())
        previous = saved["checkpoint"]
        if (not isinstance(previous, dict) or previous.get("version") != 1 or
                saved["digest"] != digest(json.dumps(previous, sort_keys=True).encode())):
            raise ValueError("invalid checkpoint")
        topic, note, since = previous["topic"], previous["note"], previous["head"]
    sections = list(re.finditer(r"(?m)^(?:#{1,4} (.+)|\*\*(Next [^*]+)\*\*)", live))
    highlights = []
    for i, match in enumerate(sections):
        body = live[match.end():sections[i+1].start() if i+1 < len(sections) else len(live)].strip()
        # A caller already using resume needs the science in the first excerpt.
        if not args.full and body.startswith("**Default for every agent.**"):
            body = body.partition("\n\n")[2] or body
        if body:
            priority = match[2] is not None
            highlights.append(dict(section=match[1] or match[2], line=1+live.count("\n", 0, match.start()),
                                   excerpt=body if args.full else clip(body, 700 if priority else 205)))
    report = dict(head=head or None, handoff=HANDOFF, sha256=digest(data), manifest=cat.status(HANDOFF, data),
                  sections=highlights if args.full else highlights[:8], section_count=len(highlights),
                  scope="Current handoff only. Changed paths compare committed revisions. Local operator state unavailable here.")
    report["pointers"] = re.findall(r"\]\(([^ )]+)\)", live)[:10]
    # Keep the research goal visible when the live handoff is replaced.
    # Older source archives may contain only the handoff.
    if ROADMAP in cat.names:
        roadmap = cat.data(ROADMAP)
        text = roadmap.decode("utf8", errors="replace").replace("\r\n", "\n")
        start = re.search(r"(?m)^## Start here[ \t]*$", text)
        if start:
            goal = text[start.end():].strip().partition("\n\n")[0]
            pointer = ROADMAP + "#start-here"
            report["direction"] = dict(source=pointer, goal=clip(goal, 360),
                                       manifest=cat.status(ROADMAP, roadmap))
            report["pointers"] = [pointer] + [p for p in report["pointers"] if p != pointer][:9]
            report["scope"] = ("Roadmap goal and current handoff. Changed paths compare committed "
                               "revisions. Local operator state unavailable here.")
    if since:
        report["delta"] = delta(cat.root, since, 1000 if args.full else 10)
    if previous:
        report["handoff_changed"] = previous["handoff_sha256"] != digest(data)
    if topic:
        report["related"] = locate(cat, topic, 3, args.full)
    if note:
        report["note"] = note
    if args.save:
        if cat.root in args.save.resolve().parents:
            raise ValueError("save your private checkpoint outside the repository")
        checkpoint = dict(version=1, head=head, handoff_sha256=digest(data), topic=topic, note=note)
        body = dict(checkpoint=checkpoint, digest=digest(json.dumps(checkpoint, sort_keys=True).encode()))
        with os.fdopen(os.open(args.save, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf8") as out:
            json.dump(body, out, sort_keys=True)
        report["saved"] = body["digest"]
    return report


PYTHON_IMPORT = re.compile(r"(?m)^[ \t]*(?:from\s+([.\w]+)\s+)?import[ \t]+(\([^)]*\)|[^\n;#]+)")
INCLUDE = re.compile(r'(?m)^\s*#\s*include\s*["<]([\w./+-]+)[">]')
SYMBOL = re.compile(r"(?m)^[ \t]*(?:(?:async\s+)?def|class|struct)\s+(\w+)|"
                    r"^[ \t]*(?:[\w:<>*&]+[ \t]+)+([a-zA-Z_]\w*)\s*\([^;{}]*?\)\s*(?:const\s*)?\{")


def is_test(path):
    name = Path(path).stem
    return "tests" in path.split("/") or name.startswith("test_") or name.endswith("_test")


def edges(path, text, names):
    folder = os.path.dirname(path)
    if path.endswith(".py"):
        for package, imported in PYTHON_IMPORT.findall(text):
            relative = package.startswith(".")
            up = len(package)-len(package.lstrip("."))
            origin = os.path.join(folder, *[".."]*(up-1)) if relative else ""
            base = package.strip(".").replace(".", "/")
            modules = [base] if base else []
            for part in imported.strip("()").split(","):
                if part.strip():
                    modules.append(os.path.join(base, part.split()[0].replace(".", "/")))
            for m in modules:
                for prefix in ([origin] if relative else [folder, "", "engine"]):
                    stem = os.path.normpath(os.path.join(prefix, m))
                    for file in (stem+".py", stem+"/__init__.py"):
                        if file in names and file != path:
                            yield file
    else:
        for dep in INCLUDE.findall(text):
            for prefix in (folder, "", "engine"):
                name = os.path.normpath(os.path.join(prefix, dep))
                if name in names and name != path:
                    yield name


def locations(text, terms, path, exact, target):
    path_words = set(words(path))
    wanted = terms - path_words
    # Match the public mechanism name and the verb commonly used in kernels.
    aliases = {"mutation": ("mutation", "mutate"), "inheritance": ("inheritance", "inherit"),
               "reproduction": ("reproduction", "reproduce", "birth")}
    lower = text.lower()
    if not all(any(v in lower for v in aliases.get(t, [t])) for t in wanted):
        return None
    possible = []
    for m in SYMBOL.finditer(text):
        symbol = m.group(1) or m.group(2)
        parts = set(words(re.sub(r"([a-z])([A-Z])", r"\1_\2", symbol)))
        if all(parts.intersection(aliases.get(t, [t])) for t in wanted):
            rank = 4*len(terms & parts) + 2*len(terms & path_words)
            rank += 8 * any(symbol in aliases.get(t, ()) for t in terms)
            rank += 10 * (symbol == target)
            if Path(path).stem in ("check", "checks", "verify"):
                rank -= 15
            possible.append((-rank, m.start(), symbol))
    if possible:
        reason, pos, symbol = min(possible)
        line = text.count("\n", 0, pos)+1
        snippet = text[pos:].splitlines()[0]
    else:
        for line, snippet in enumerate(text.splitlines(), 1):
            if all(t in snippet.lower() for t in wanted):
                break
        else:
            return None
        symbol, reason = None, 1
    return (0 if exact else reason, path, dict(at=f"{path}:{line}", symbol=symbol, excerpt=clip(snippet, 155)))


def impact(root: Path, target: str, limit: int = 6, full: bool = False):
    cat = Catalog(root)
    names = {p for p in cat.names if p.endswith(SOURCE)}
    forward, reverse, hits = {}, defaultdict(set), []
    terms = set(words(target))
    if not terms:
        raise ValueError("specify a path, symbol or topic")
    exact = target in names
    for name in sorted(names):
        text = cat.data(name).decode("utf8", errors="replace")
        forward[name] = set(edges(name, text, names))
        for dep in forward[name]:
            reverse[dep].add(name)
        if name == target or (not exact and not is_test(name)):
            found = locations(text, terms if not exact else set(), name, exact, target)
            if found:
                hits.append(found)
    definitions = [hit for hit in hits if hit[2]["symbol"]]
    hits = sorted(definitions or hits)
    if definitions and not exact:
        # Keep each language represented when searching a broad mechanism.
        top = {}
        for hit in hits:
            language = "python" if hit[1].endswith(".py") else "cuda" if hit[1].endswith((".cu", ".cuh")) else "native"
            hit[2]["language"] = language
            top.setdefault(language, hit)
        hits = list(top.values()) + [h for h in hits if h not in top.values()]
    selected = hits if full else hits[:limit]
    starts = [path for _, path, _ in selected]
    # Keep shortest static import/include paths. Dynamic loading stays unresolved.
    distance, todo = dict.fromkeys(starts, 0), deque(starts)
    while todo:
        path = todo.popleft()
        for dependent in sorted(reverse[path]):
            if dependent not in distance:
                distance[dependent] = distance[path]+1
                todo.append(dependent)
    ordered = sorted(distance, key=lambda p: (distance[p], p))
    tests = [p for p in ordered if is_test(p)]
    callers = [p for p in ordered if not is_test(p) and distance[p]]
    dependencies = sorted({dep for path in starts for dep in forward[path]})
    cap = None if full else limit
    return dict(target=target, matches=len(hits), locations=[r for _, _, r in selected],
                dependencies=dependencies[:cap], consumers=callers[:cap], consumer_count=len(callers),
                tests=tests[:cap], test_count=len(tests), unavailable=cat.unavailable[:limit],
                unavailable_count=len(cat.unavailable),
                scope="Approximate static Python imports and C/C++ includes from displayed locations. Dynamic loading, build flags and generated sources can change coverage.")


def code(args):
    result = impact(ROOT, args.target, args.limit, args.full)
    result["operation"] = args.operation
    if args.operation == "impact" and not args.full:
        # Keep relative paths usable as-is. Avoid repeating a known target in
        # both the request and a first, often unrelated, symbol definition.
        result["scope"] = "Static imports/includes only. Dynamic and generated edges unknown."
        if Path(args.target).suffix in SOURCE and result["matches"] == 1 and (
                result["locations"][0]["at"].rsplit(":",1)[0] == args.target):
            hit = result["locations"][0]
            result["locations"] = [dict(symbol=hit["symbol"], line=int(hit["at"].rsplit(":",1)[1]))]
            result.pop("matches")
        for field in ("dependencies", "unavailable", "unavailable_count"):
            if not result[field]:
                result.pop(field)
        result.pop("operation")
    if args.operation == "explain":
        cat = Catalog(ROOT)
        for hit in result["locations"]:
            path, raw = hit["at"].rsplit(":", 1)
            lines = cat.data(path).decode("utf8", errors="replace").splitlines()
            start = int(raw)-1
            if args.full:
                hit["excerpt"] = "\n".join(lines[start:start+12])
            else:
                block = [lines[start]]
                for line in lines[start+1:start+5]:
                    if sum(map(len, block)) + len(line) > 250 or not line.strip():
                        break
                    block.append(line)
                hit["excerpt"] = " ".join(line.strip() for line in block)
    return result


def register(subparsers):
    p = subparsers.add_parser("resume", help="read the current public handoff and committed changes")
    p.add_argument("--topic")
    p.add_argument("--since", metavar="REF")
    p.add_argument("--note", help="private current work and next step to carry into a fresh thread")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--save", type=Path, help="new checkpoint outside the repository")
    group.add_argument("--restore", type=Path, help="checkpoint from a prior opening")
    p.set_defaults(handler=resume)
    p = subparsers.add_parser("evidence", help="look up public evidence or open an indexed excerpt")
    p.add_argument("query", nargs="?")
    p.add_argument("--read", metavar="FILE:LINE")
    p.add_argument("--limit", type=int, choices=range(1, 101), default=4, metavar="N")
    p.set_defaults(handler=evidence)
    p = subparsers.add_parser("code", help="locate symbols and inspect approximate dependency impact")
    p.add_argument("operation", choices=("explain", "impact"))
    p.add_argument("target")
    p.add_argument("--limit", type=int, choices=range(1, 101), default=6, metavar="N")
    p.set_defaults(handler=code)
