"""Portable, read-only views over public sources. No actor state or index required."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from collections import Counter, defaultdict, deque

ROOT = Path(__file__).resolve().parents[2]
HANDOFF = "CHATGPT_HANDOFF.md"
ROADMAP = "ROADMAP.md"
SOURCE = (".py", ".h", ".hpp", ".cpp", ".cu", ".cuh", ".cc", ".c", ".cxx", ".hxx", ".hh", ".ipp", ".inl", ".inc")
LIMITS = re.compile(r"\b(limitations?|inconclusive|unpriced|uncertain|failed|contradict\w*|"
                    r"revers\w+|missed|no effect|not significant|does not|counterexample\w*)\b", re.I)


def git(root, *args):
    if any(os.getenv(k) for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                                  "GIT_COMMON_DIR", "GIT_OBJECT_DIRECTORY", "GIT_NAMESPACE")):
        raise ValueError("unset Git target overrides before reading this checkout")
    try:
        p = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args], capture_output=True, timeout=30)
    except FileNotFoundError:
        return None
    return p.stdout.decode("utf8") if p.returncode == 0 else None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _stamp(path):
    """Best-effort concurrent edit detection, never a substitute for hashing."""
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return (info.st_dev, info.st_ino, info.st_mode, info.st_size,
            info.st_mtime_ns, info.st_ctime_ns)


class Catalog:
    """Only indexed regular files below root. No traversal of untracked archives."""
    def __init__(self, root, *, snapshot=False):
        self.root = Path(root).resolve()
        manifest = self.root / "SOURCE_MANIFEST.json"
        self._stamps = {manifest: _stamp(manifest)} if snapshot else None
        if manifest.is_symlink():
            raise ValueError("manifest must be local")
        records = json.loads(manifest.read_bytes())["files"] if manifest.exists() else []
        self.hashes = {r["path"]: r["sha256"] for r in records}
        self.index = None
        if snapshot and (self.root/".git").exists():
            # Bind the inventory and index digest to the same Git read.
            entries = git(self.root, "ls-files", "--stage", "-z")
            if entries is None:
                raise ValueError("cannot read checkout index")
            self.index = digest(entries.encode())
            self.names = sorted(e.split("\t", 1)[1] for e in entries.split("\0") if e)
        else:
            tracked = git(self.root, "ls-files", "-z") if (self.root/".git").exists() else None
            self.names = sorted(filter(None, tracked.split("\0"))) if tracked is not None else sorted(self.hashes)
        if not self.names:
            raise ValueError("expected a Git checkout or SOURCE_MANIFEST.json")
        if any(Path(p).is_absolute() or ".." in Path(p).parts for p in self.names):
            raise ValueError("invalid indexed path")
        self.unavailable = []

    def data(self, name):
        path = self.root / name
        if self._stamps is not None and path not in self._stamps:
            self._stamps[path] = _stamp(path)
        if not path.is_file() or path.resolve() != path or self.root not in path.parents:
            self.unavailable.append(name)
            return b""
        return path.read_bytes()

    def verify_snapshot(self, head):
        # A dirty file can change without altering Git's porcelain status.
        # Recheck after the last requested view, before saving or reporting a
        # delta. Keep these transient stamps out of the portable checkpoint.
        if bool(head) != (self.root/".git").exists() or bool(head) != (self.index is not None):
            raise ValueError("checkout changed during snapshot, retry")
        if head:
            entries = git(self.root, "ls-files", "--stage", "-z")
            if (entries is None or digest(entries.encode()) != self.index
                    or head != (git(self.root, "rev-parse", "HEAD") or "").strip()):
                raise ValueError("checkout changed during snapshot, retry")
        if any(_stamp(path) != before for path, before in self._stamps.items()):
            raise ValueError("indexed files changed during snapshot, retry")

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
    changed = git(root, "diff", "--no-renames", "--name-only", "-z", commit.strip(), "HEAD", "--")
    if changed is None:
        raise ValueError("cannot compare revisions")
    paths = sorted(filter(None, changed.split("\0")), key=lambda p: (p.endswith(("MANIFEST.in", "SOURCE_MANIFEST.json")), p))
    return dict(since=commit.strip(), changed_count=len(paths), changed=paths[:limit])


def _sections(live):
    """Keep the original section text for change detection, even past the excerpt."""
    marks = list(re.finditer(r"(?m)^(?:#{1,4} (.+)|\*\*(Next [^*\n]+)\*\*)", live))
    for i, match in enumerate(marks):
        end = marks[i+1].start() if i+1 < len(marks) else len(live)
        body = live[match.end():end].strip()
        if body:
            yield dict(section=match[1] or match[2], line=1+live.count("\n", 0, match.start()), excerpt=body)


def _anchor(sections, track):
    return next((f"{HANDOFF}:{r['line']}" for r in sections
                 if r["section"].casefold().startswith(f"next {track} ")), None)


def _bounded(sections, cap):
    """Keep both track priorities even if many other sections changed."""
    if cap is None or len(sections) <= cap:
        return sections
    priority, other = [], []
    for row in sections:
        if row["section"].casefold().startswith(("next cpu ", "next gpu ")):
            priority.append(row)
        else:
            other.append(row)
    return sorted(priority + other[:max(0, cap-len(priority))], key=lambda row: row["line"])


def _checkpoint(path, root, head, incremental):
    if path.is_symlink() or not path.is_file() or path.resolve().is_relative_to(root):
        raise ValueError("use a regular private checkpoint outside the repository")
    saved = json.loads(path.read_bytes())
    state = saved.get("checkpoint") if isinstance(saved, dict) else None
    if (not isinstance(state, dict) or type(state.get("version")) is not int or
            state["version"] not in (1, 2) or
            saved.get("digest") != digest(json.dumps(state, sort_keys=True).encode())):
        raise ValueError("invalid checkpoint")
    if (not isinstance(state.get("head"), str) or
            not isinstance(state.get("handoff_sha256"), str) or
            any(k not in state or not isinstance(state[k], (str, type(None))) for k in ("topic", "note"))):
        raise ValueError("invalid checkpoint fields")
    if state["version"] == 2:
        files, sections = state.get("files"), state.get("sections")
        if (not isinstance(files, dict) or files.get(HANDOFF) != state["handoff_sha256"]
                or not isinstance(sections, list) or not all(
                    isinstance(pair, list) and len(pair) == 2 and all(isinstance(v, str) for v in pair)
                    for pair in sections)):
            raise ValueError("invalid snapshot inventory")
    before = state["head"]
    if head:
        # A clone of the same history can resume. An unrelated history, lost
        # base, or a switch to an older branch must not report no changes.
        if (not isinstance(before, str) or not re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", before)
                or git(root, "merge-base", "--is-ancestor", before, head) is None):
            raise ValueError("checkpoint base unavailable or unrelated to current HEAD")
    elif before or state.get("archive") != digest(os.fsencode(root)):
        raise ValueError("checkpoint from another source archive or checkout")
    if incremental and state["version"] == 1:
        raise ValueError("save a new checkpoint before requesting deltas")
    return state


def _snapshot(cat, head, handoff, sections, topic, note):
    # Check actual indexed contents, including edits with unchanged file size.
    # No untracked content or file names are exported. Hashes are local only.
    files = {}
    for path in cat.names:
        before = len(cat.unavailable)
        blob = cat.data(path)
        if len(cat.unavailable) == before:
            files[path] = digest(blob)
    if files.get(HANDOFF) != digest(handoff):
        raise ValueError("handoff changed during snapshot")
    state = dict(version=2, head=head, handoff_sha256=files[HANDOFF], topic=topic,
                 note=note, files=files, unavailable=cat.unavailable.copy(),
                 sections=[[r["section"], digest(r["excerpt"].encode())] for r in sections])
    if head:
        status = git(cat.root, "status", "--porcelain=v1", "--no-renames", "-z")
        if status is None:
            raise ValueError("cannot read stable checkout identity")
        state.update(worktree="dirty" if status else "clean", index=cat.index,
                     status=digest(status.encode()))
    else:
        state.update(archive=digest(os.fsencode(cat.root)), worktree="archive")
    return state


def _save(path, root, checkpoint):
    if path.resolve().is_relative_to(root):
        raise ValueError("save your private checkpoint outside the repository")
    body = dict(checkpoint=checkpoint, digest=digest(json.dumps(checkpoint, sort_keys=True).encode()))
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf8") as out:
        json.dump(body, out, sort_keys=True)
    return body["digest"]


def _increment(previous, now, sections, manifest, full):
    changed = previous != now
    result = dict(changed=changed, head=now["head"] or None, manifest=manifest,
                  cpu=_anchor(sections, "cpu"), gpu=_anchor(sections, "gpu"),
                  worktree=now["worktree"], scope="Indexed files. Check both live routes with assist tracks.")
    for key in ("topic", "note"):
        if now[key]:
            result[key] = now[key]
    cap = None if full else 10
    if now["unavailable"]:
        result.update(unavailable=now["unavailable"][:cap], unavailable_count=len(now["unavailable"]))
    if not changed:
        # The exact revision is already in the validated checkpoint. An
        # unchanged poll still needs both priorities and any unavailable paths.
        if not full:
            del result["head"]
        return result

    a, b = previous["files"], now["files"]
    result.update(since=previous["head"] or None, handoff_changed=a[HANDOFF] != b[HANDOFF])
    for key, paths in (("added", b.keys()-a.keys()), ("removed", a.keys()-b.keys()),
                       ("modified", {k for k in a.keys() & b.keys() if a[k] != b[k]})):
        if paths:
            result[key] = sorted(paths, key=lambda p: (p in ("MANIFEST.in", "SOURCE_MANIFEST.json"), p))[:cap]
            if cap and len(paths) > cap:
                result[key+"_count"] = len(paths)
    if previous.get("index") != now.get("index"):
        result["index_changed"] = True
    if previous.get("status") != now.get("status"):
        result["status_changed"] = True
    if result["handoff_changed"]:
        old = Counter(name for name, _ in previous["sections"])
        new = Counter(name for name, _ in now["sections"])
        result["removed_sections"] = list((old-new).elements())
        known = Counter(map(tuple, previous["sections"]))
        updates = []
        for record, section in zip(now["sections"], sections):
            key = tuple(record)
            if known[key]:
                known[key] -= 1
            else:
                updates.append(section)
        result["sections"] = _bounded(updates, cap)
        if len(updates) != len(result["sections"]):
            result["section_count"] = len(updates)
    return result


def _direction(cat):
    # Keep the research goal visible when the live handoff is replaced.
    # Older source archives may contain only the handoff.
    if ROADMAP in cat.names:
        roadmap = cat.data(ROADMAP)
        text = roadmap.decode("utf8", errors="replace").replace("\r\n", "\n")
        start = re.search(r"(?m)^## Start here[ \t]*$", text)
        if start:
            goal = text[start.end():].strip().partition("\n\n")[0]
            pointer = ROADMAP + "#start-here"
            return dict(source=pointer, goal=clip(goal, 360),
                        manifest=cat.status(ROADMAP, roadmap))
    return None


def resume(args):
    cat = Catalog(ROOT, snapshot=args.save or args.delta)
    if HANDOFF not in cat.names:
        raise ValueError("no indexed handoff")
    data = cat.data(HANDOFF)
    live = current(data.decode("utf8"))
    if not live.strip():
        raise ValueError("no current handoff")
    head = (git(cat.root, "rev-parse", "HEAD") or "").strip() if (cat.root/".git").exists() else ""
    if (args.save or args.restore) and (cat.root/".git").exists() and not head:
        raise ValueError("checkpoint requires a readable Git revision")
    if args.delta and not args.restore:
        raise ValueError("--delta requires --restore")
    topic, note, since = args.topic, args.note, args.since
    previous = None
    if args.restore:
        if any(value is not None for value in (topic, note, since)):
            raise ValueError("restore reads the original topic, note and revision")
        previous = _checkpoint(args.restore, cat.root, head, args.delta)
        topic, note, since = previous["topic"], previous["note"], previous["head"]
    sections = list(_sections(live))
    manifest = cat.status(HANDOFF, data)
    if args.save or args.delta:
        checkpoint = _snapshot(cat, head, data, sections, topic, note)
        if args.delta:
            changes = _increment(previous, checkpoint, sections, manifest, args.full)
            if args.full or previous["files"].get(ROADMAP) != checkpoint["files"].get(ROADMAP):
                changes["direction"] = _direction(cat)
            elif ROADMAP in checkpoint["files"]:
                changes["scope"] = "Indexed files. See ROADMAP.md#start-here and assist tracks."
            cat.verify_snapshot(head)
            if args.save:
                changes["saved"] = _save(args.save, cat.root, checkpoint)
            return changes
    highlights = []
    for section in sections:
        body = section["excerpt"]
        # A caller already using resume needs the science in the first excerpt.
        if not args.full and body.startswith("**Default for every agent.**"):
            body = body.partition("\n\n")[2] or body
        width = 700 if section["section"].startswith("Next ") else 205
        highlights.append(dict(section, excerpt=body if args.full else clip(body, width)))
    report = dict(head=head or None, handoff=HANDOFF, sha256=digest(data), manifest=manifest,
                  sections=_bounded(highlights, None if args.full else 8), section_count=len(highlights),
                  scope="Current handoff only. Changed paths compare committed revisions. Local operator state unavailable here.")
    report["pointers"] = re.findall(r"\]\(([^ )]+)\)", live)[:10]
    direction = _direction(cat)
    if direction:
        pointer = direction["source"]
        report["direction"] = direction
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
        cat.verify_snapshot(head)
        report["saved"] = _save(args.save, cat.root, checkpoint)
        report["worktree"] = checkpoint["worktree"]
    return report


PYTHON_IMPORT = re.compile(r"\b(?:from\s+([.\w]+)\s*)?import\b\s*(\([^)]*\)|[^\n;#]+)")
# Ignore commented directives and raw strings used by generated-kernel templates.
INCLUDE = re.compile(r'(?m)^[ \t]*#[ \t]*include[ \t]*["<](?P<include>[\w./+-]+)[">]|'
                     r'//[^\n]*|/\*[\s\S]*?\*/|R"([^()\s]{0,16})\([\s\S]*?\)\2"|'
                     r'"(?:\\.|[^"\\\n])*"')
SYMBOL = re.compile(r"(?m)^[ \t]*(?:(?:async\s+)?def|class|struct)\s+(\w+)|"
                    r"^[ \t]*(?:[\w:<>*&]+[ \t]+)+([a-zA-Z_]\w*)\s*\([^;{}]*?\)\s*(?:const\s*)?\{")


def is_test(path):
    name = Path(path).stem
    return "tests" in path.split("/") or name.startswith("test_") or name.endswith("_test")


def _imports(text, verify):
    """Scan cheaply for candidates, then parse only the reachable Python edges."""
    if verify:
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Import):
                yield "", [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                yield "."*node.level + (node.module or ""), [item.name for item in node.names]
        return
    for package, imported in PYTHON_IMPORT.findall(text.replace("\\\n", "")):
        imported = re.sub(r"#[^\n]*", "", imported)
        yield package, [part.split()[0] for part in imported.strip("()").split(",") if part.strip()]


def edges(path, text, names, verify=False):
    folder = os.path.dirname(path)
    if path.endswith(".py"):
        for package, imported in _imports(text, verify):
            relative = package.startswith(".")
            up = len(package)-len(package.lstrip("."))
            origin = os.path.join(folder, *[".."]*(up-1)) if relative else ""
            base = package.strip(".").replace(".", "/")
            modules = [base] if base else []
            modules += [os.path.join(base, item.replace(".", "/")) for item in imported]
            for m in modules:
                for prefix in ([origin] if relative else [folder, "", "engine"]):
                    stem = os.path.normpath(os.path.join(prefix, m))
                    for file in (stem+".py", stem+"/__init__.py"):
                        if file not in names:
                            continue
                        if file != path:
                            yield file
                        # Importing a dotted submodule also loads the package.
                        parent = os.path.dirname(stem)
                        while parent and parent != prefix:
                            init = parent+"/__init__.py"
                            if init in names and init != path:
                                yield init
                            parent = os.path.dirname(parent)
    else:
        text = text.replace("\\\n", "")
        for match in INCLUDE.finditer(text):
            dep = match["include"]
            if dep:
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


def impact(root: Path, target: str, limit: int = 6, full: bool = False, *,
           brief=False, why=None):
    cat = Catalog(root)
    names = {p for p in cat.names if p.endswith(SOURCE)}
    forward, reverse, hits = {}, defaultdict(set), []
    terms = set(words(target))
    if not terms:
        raise ValueError("specify a path, symbol or topic")
    exact = target in names
    if (brief or why is not None) and not exact:
        raise ValueError("use an indexed source path for --brief or --why")
    if why is not None and (why not in names or why.endswith(".py") != target.endswith(".py")):
        raise ValueError("specify an indexed consumer path in the same static graph")
    if exact:
        # The static edge model has no cross-language build or dispatch links.
        names = {p for p in names if p.endswith(".py") == target.endswith(".py")}
    for name in sorted(names):
        text = cat.data(name).decode("utf8", errors="replace")
        forward[name] = set(edges(name, text, names))
        for dep in forward[name]:
            reverse[dep].add(name)
        if name == target and name in cat.unavailable:
            raise ValueError("source unavailable")
        if name == target or (not exact and not is_test(name)):
            found = locations(text, terms if not exact else set(), name, exact, target)
            if exact and not found:
                found = (0, name, dict(at=f"{name}:1", symbol=None, excerpt=""))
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
    checked = set()

    def dependencies(path):
        if path.endswith(".py") and path not in checked:
            try:
                source = cat.data(path).decode("utf8", errors="replace")
                forward[path] = set(edges(path, source, names, verify=True))
            except (SyntaxError, RecursionError):
                # Preserve conservative candidates if another Python dialect
                # is in use, but never silently present them as verified.
                cat.unavailable.append(path)
            checked.add(path)
        return forward[path]

    # Keep shortest static import/include paths. Dynamic loading stays unresolved.
    distance, todo = dict.fromkeys(starts, 0), deque(starts)
    predecessor = {}
    while todo:
        path = todo.popleft()
        for dependent in sorted(reverse[path]):
            if dependent not in distance and path in dependencies(dependent):
                predecessor[dependent] = path
                distance[dependent] = distance[path]+1
                todo.append(dependent)
    ordered = sorted(distance, key=lambda p: (distance[p], p))
    tests = [p for p in ordered if is_test(p)]
    callers = [p for p in ordered if not is_test(p) and distance[p]]

    def chain(path):
        result = [path]
        while path in predecessor:
            path = predecessor[path]
            result.append(path)
        return result[::-1]

    cap = None if full else limit
    if why is not None:
        return dict(scope="Static imports/includes only.", chain=chain(why) if why in distance else [],
                    consumer=why, unavailable_count=len(cat.unavailable))
    if brief:
        direct = sum(distance[path] == 1 for path in callers)
        result = dict(scope="static", direct=direct, indirect=len(callers)-direct,
                      tests=tests[:cap])
        if len(result["tests"]) < len(tests):
            result["test_count"] = len(tests)
        if cat.unavailable:
            result["unavailable_count"] = len(cat.unavailable)
        return result
    deps = sorted({dep for path in starts for dep in dependencies(path)})
    return dict(target=target, matches=len(hits), locations=[r for _, _, r in selected],
                dependencies=deps[:cap], consumers=callers[:cap], consumer_count=len(callers),
                **({"test_paths": [chain(t) for t in tests]} if full else {}),
                tests=tests[:cap], test_count=len(tests), unavailable=cat.unavailable[:limit],
                unavailable_count=len(cat.unavailable),
                scope="Approximate static Python imports and C/C++ includes from displayed locations. Dynamic loading, build flags and generated sources can change coverage.")


def code(args):
    if args.brief or args.why is not None:
        if args.operation != "impact" or args.full and args.brief:
            raise ValueError("use --brief or --why with code impact, and omit --full when using --brief")
        return impact(ROOT, args.target, args.limit, args.full, brief=args.brief, why=args.why)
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
    p.add_argument("--delta", action="store_true", help="show indexed changes since --restore, including local edits")
    p.add_argument("--since", metavar="REF")
    p.add_argument("--note", help="private current work and next step to carry into a fresh thread")
    p.add_argument("--save", type=Path, help="new private checkpoint outside the repository, optionally after --restore")
    p.add_argument("--restore", type=Path, help="checkpoint from a prior opening")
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
    details = p.add_mutually_exclusive_group()
    details.add_argument("--brief", action="store_true", help="static non-test consumer counts and affected tests for a source path")
    details.add_argument("--why", metavar="CONSUMER", help="show a shortest static path to one consumer or test")
    p.set_defaults(handler=code)
