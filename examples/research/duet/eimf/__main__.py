"""Entrypoint for the independent, offline EIMF readers."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import sys

from . import (attribution, captures, characterize, diagnostics, evidence, explore, lab, observation,
               profile, protocol, report, stream, study, yield_bounds)
from .records import encode, load, loads, seal, require


def parser():
    cli = argparse.ArgumentParser(description="EIMF 1.1 • archived evidence and offline diagnostics")
    commands = cli.add_subparsers(dest="command", required=True)

    from . import retrospect
    retrospect.configure(commands.add_parser("retrospect", help="find and explain historical action rules"))

    def reader(name, description):
        p = commands.add_parser(name, help=description)
        p.add_argument("--json", action="store_true", help="emit a canonical envelope with SHA-256")
        return p

    reader("report", "combined historical scientific report")
    p = commands.add_parser("experience-seeking", help="Week 2 staged learning, autonomous sampling, and confidence battery")
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--origins", type=int, default=128)
    p.add_argument("--ticks", type=int, default=1024)
    p.add_argument("--pop-size", type=int, default=64)
    p.add_argument("--fresh-receipt", type=Path, help="optional sealed fresh.json or detailed decompose receipt")
    commands.add_parser("explore", help="write the standalone interactive HTML report to stdout")
    reader("profile", "time-specific 28-capability registry").add_argument(
        "file", nargs="?", help="sealed profile input, default to the archived W32 sample")
    reader("diagnose", "twelve stages and evidence-specific follow-ups")
    commands.add_parser("assess", help="reduce registered, sealed origin-level evidence"
                        ).add_argument("file", help="eimf.evidence-input.v1 JSON file or - for stdin")
    p = commands.add_parser("power", help="plan a fixed-horizon bounded-contrast study")
    p.add_argument("--endpoints", required=True, type=int)
    p.add_argument("--gap", required=True, type=float, help="advantage above the practical threshold")
    p = commands.add_parser("yield-bounds", help="binary yield under independent origin sampling")
    p.add_argument("--successes", required=True, type=int)
    p.add_argument("--assigned", required=True, type=int)
    p.add_argument("--missing", type=int, default=0)
    p.add_argument("--endpoints", type=int, default=1)
    reader("characterize", "matched detached T1 and T2, two stocks and exposure modes"
           ).add_argument("--repeats", type=int, default=8, help="1 to 8, paired within one origin")
    reader("subject", "an archived individual by founding key").add_argument("origin", type=int)
    for name, module in diagnostics.READERS.items():
        p = reader(name, module.__doc__.splitlines()[0])
        if name == "threshold":
            p.add_argument("--pairs", action="store_true", help="include all pairs with --json")
    for name, module in (("lab", lab), ("attribute", attribution), ("lab-study", study)):
        if name == "lab-study":
            p = commands.add_parser(name, help=module.__doc__)
        else:
            p = reader(name, module.__doc__.splitlines()[0])
            p.add_argument("--origin", type=int, help="restrict to one archived entrant")
        p.add_argument("--task", choices=protocol.TASKS, default="T1" if name == "lab" else "T2")
        p.add_argument("--mode", choices=protocol.MODES, default="autonomous")
        p.add_argument("--stock", choices=protocol.STOCKS, default="32")
        p.add_argument("--repeats", type=int, default=1 if name == "lab" else 8,
                       help="1 to 8, paired within one origin")
        if name == "lab":
            p.add_argument("--details", action="store_true", help="each decision with --origin and --json")
    p = commands.add_parser("schedule", help="emit the full detached offer plan as JSON")
    p.add_argument("origin", type=int)
    p.add_argument("--task", choices=protocol.TASKS, default="T1")
    p.add_argument("--repeat", type=int, default=0)
    commands.add_parser("stream-archive", help="emit sealed historical observation waves as JSONL")
    commands.add_parser("capture-archive", help="emit the archived W32 panel as raw capture JSONL")
    for name, description in (
        ("stream", "consume sealed waves and emit advisory reports as JSONL"),
        ("captures", "convert new raw W32 observations to sealed observation waves"),
        ("review", "investigate a mixed draw on new W32 captures"),
    ):
        commands.add_parser(name, help=description).add_argument("file", help="input file or - for stdin")
    return cli


def emit(data):
    print(encode(data).decode("ascii"), flush=True)


def main():
    args = parser().parse_args()
    command = args.command
    if command == "retrospect":
        result = args.handler(args)
        if args.reader == "explain" and not args.json and not args.verify:
            from .retrospect.explain import markdown
            print(markdown(result["payload"]))
        else:
            emit(result)
        return
    if command == "explore":
        print(explore.render())
        return
    if command == "experience-seeking":
        from . import experience_seeking
        emit(seal(command, experience_seeking.build(
            n_episodes=args.episodes, n_origins=args.origins, ticks=args.ticks,
            pop_size=args.pop_size, fresh_receipt_path=args.fresh_receipt,
        )))
        return
    if command == "assess":
        data = loads(sys.stdin.read()) if args.file == "-" else load(args.file)
        emit(seal(command, evidence.assess(data)))
        return
    if command == "lab-study":
        emit(study.build(task=args.task, stock=args.stock, mode=args.mode, repeats=args.repeats))
        return
    if command == "power":
        emit(seal(command, evidence.plan(args.endpoints, args.gap)))
        return
    if command == "yield-bounds":
        emit(seal(command, yield_bounds.interval(args.successes, args.assigned, args.missing,
                                                 args.endpoints)))
        return
    processors = {"stream": stream.read, "captures": captures.read, "review": captures.investigate}
    if command in processors:
        source = nullcontext(sys.stdin.buffer) if args.file == "-" else open(args.file, "rb")
        with source as handle:
            for document in processors[command](handle):
                emit(document)
        return
    if command in ("stream-archive", "capture-archive"):
        source = stream if command == "stream-archive" else captures
        for document in source.archive():
            emit(document)
        return
    if command == "schedule":
        emit(seal(command, protocol.schedule(args.task, args.origin, args.repeat).manifest()))
        return
    if command == "subject":
        result, render = report.subject(args.origin), report.subject_markdown
    elif command == "profile":
        result = profile.reduce(load(args.file)) if args.file else profile.historical(observation.build())
        render = profile.markdown
    else:
        module = dict(diagnostics.READERS, diagnose=diagnostics, report=report, lab=lab,
                      characterize=characterize, attribute=attribution)[command]
        options = {}
        if command in ("lab", "attribute"):
            require(not getattr(args, "details", False) or args.json, "--details requires --json and --origin")
            options = {k: v for k, v in vars(args).items() if k not in ("json", "command")}
        elif command == "characterize":
            options["repeats"] = args.repeats
        elif command == "threshold":
            require(not args.pairs or args.json, "--pairs requires --json")
            options["include_pairs"] = args.pairs
        result, render = module.build(**options), module.markdown
    if args.json:
        emit(seal(command, result))
    else:
        print(render(result))


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(1)
    except (ValueError, KeyError, TypeError, OSError, AssertionError, RuntimeError, ArithmeticError) as exc:
        sys.exit(f"EIMF could not complete the request. {exc}")
