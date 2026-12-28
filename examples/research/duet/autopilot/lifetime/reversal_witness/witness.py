"""One engineered Duet controller on selected development schedules, no census."""
import argparse
from hashlib import sha256
import json

from examples.research.duet.autopilot.lifetime.reversal import controls, native, paired
from examples.research.duet.autopilot.lifetime.reversal import protocol as task
from examples.research.duet.autopilot.lifetime.reversal.census import check

# (input, links from preceding rows plus diagonal, gather motor)
ROWS = ((1, (-1,), 1),
        (-1, (1, 0), 0),
        (0, (0, 1, 0), -3),
        (-1, (0, 0, 1, 0), 1),
        (0, (-1, 1, 1, 1, 0), 3),
        (1, (1, -1, -1, 1, 0, 0), -1))
SEEDS = (12004, 12006, 12010, 12011, 12014, 12019)
LEVELS = (24, 40, 56, 72)
TRACE = "fd3636182b5028f808d6cec67a560c21f35b49fa14e4588d2682635ea71a4558"


def text(values):
    return " ".join(map(str, values))


def construct():
    strand = [0] * 90
    for i, (sense, links, motor) in enumerate(ROWS):
        check(len(links) == i + 1, "wrong triangle")
        k = i * (i + 9)
        strand[k], strand[k + 7] = sense, motor
        for j, link in enumerate(links):
            strand[k + 9 + 2 * j] = link
    check(max(map(abs, strand)) <= 3, "illegal allele")
    zero, warm = (0,) * 6, (41,) * 7
    base = [32 * v for v in (0, -1, -1, -1, -1, 6, -1)]
    cap = dict(agent="1", first_strand=text(strand), second_strand=text([0] * 90),
               gain="96", native_scores=text(base), prefix=text(zero), oldest_first=text(warm),
               factual_hidden="41 -41 0 -82 -82 41", actual="0")
    model, trace = native.Model(cap), []
    actor = native.Actor(model, False, trace, zero)
    for x in warm:
        actor.receive(x)
    check(actor.hidden() == model.initial and actor.scores() == (0, -32, -32, -32, -32, -192, -32),
          "conditioning drift")
    return cap, native.encode(model, trace)


def choice(a, u, x):
    # Closed form after reading (x, x). Check conditions for no relevant clipping.
    c, d, e, f = a - x, -a - x, 2 * a - 3 * x - u, 2 * x - u
    check(max(map(abs, (a, c, a - u - x))) <= 1023, "outside proof range")

    def sign(v):
        return (v > 0) - (v < 0)

    delta = 2 + sign(a) - 3 * sign(c) + sign(d) + 3 * sign(e) - sign(f)
    return 5 if delta > 0 else 0


def actions(a, u):
    return "".join(str(choice(a, u, x)) for x in LEVELS)


def closure(plan, cap, result):
    for a, code in ((41, "0055"), (113, "5500")):
        check(actions(a, 84) == actions(84 - a, 84) == code, "hit cycle")
    check(plan.changes == (16, 40) and plan.gaps == (24, 22), "selected schedule")
    states = ((113, -113, 29, -137, 10, 84), (41, -41, -43, -65, -134, 84))
    for branch, state in zip(task.HISTORIES, states, strict=True):
        actor = native.Actor(native.Model(cap), False, [])
        events, _ = task.play(plan, branch, actor, [])
        check(task.measure(plan, events, branch) == result["branches"][branch], "play drift")
        # No gap before decision 16. Include its earned feedback in the state.
        check(actor.rows[3 * 16 - 1][1:7] == actor.hidden() == state, "suffix did not close")
    return states


def audit(plan, result):
    check(plan.family == "level" and plan.gather in ((0, 1), (2, 3)), "outside selected maps")
    for j, name in enumerate(("informative", "opposite")):
        a = u = 41
        observed = result["branches"][name]
        for i, key in enumerate(plan.cues):
            action = choice(a, u, LEVELS[key])
            goal = (key in plan.gather) ^ (plan.changes[0] <= i < plan.changes[1]) ^ bool(j)
            hit = action == 5 * goal
            check(action == int(observed["actions"][i]) and
                  observed["feedback"][i] == ("+" if hit else "-"), "scalar reconstruction")
            u = 84 if hit else 12
            a = u - a
            check(abs(a) <= 1023, "feedback clipping")
            if i + 1 in (28, 48):
                g = int(i + 1 == 48)
                u = 48
                check(abs(u - a) <= 1023, "gap clipping")
                if plan.gaps[g] % 2:
                    a = u - a
                probe = result["probes"][g]["actions"]
                check(probe[j] == actions(a, u) and probe[2] == actions(0, 0) == "0000",
                      "frozen probe reconstruction")


def run():
    cap, (inputs, truth) = construct()
    rows = []
    for seed in SEEDS:
        plan = task.schedule(seed, "level")
        other = paired.mirror(plan)
        left, msg, trace = native.assess(plan, cap)
        right, msg2, trace2 = native.assess(other, cap)
        inputs += msg + msg2
        truth += trace + trace2
        audit(plan, left)
        audit(other, right)
        rivals, mirrored = controls.shortcuts(plan), controls.shortcuts(other)
        paired_rivals = {k: paired.totals(rivals, mirrored, k) for k in controls.SHORTCUTS}
        b = left["branches"]
        single = task.margins(b, list(rivals.values()))
        pair = paired.comparison(b, right["branches"], paired_rivals)
        check(left["screen"] == right["screen"] == (seed == 12014), "screen drift")
        check(pair["passes"] == (seed in (12014, 12019)), "paired margin drift")
        states = None
        if seed == 12014:
            states = closure(plan, cap, left)
            check(not single["passes"] and rivals["threshold"]["post"] == [16, 0],
                  "single orientation threshold")
        rows.append(dict(seed=seed, gaps=plan.gaps, screen=left["screen"],
                         post={k: v["post"] for k, v in b.items()},
                         last=[b[k]["last"] for k in task.HISTORIES],
                         net=[b[k]["net"] for k in task.HISTORIES],
                         probes=left["probes"], single=single, pair=pair, closed_states=states))
    check(truth.count(b"\n") == 23767 and sha256(truth).hexdigest() == TRACE, "trace drift")
    return rows, inputs, truth


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", action="store_true", help="also replay both CPU builds")
    args = cli.parse_args()
    rows, inputs, truth = run()
    if args.native:
        native.verify(inputs, truth)
    print(json.dumps(dict(records=rows, updates=truth.count(b"\n"),
                          trace_sha256=sha256(truth).hexdigest(),
                          both_cpu_builds=args.native), sort_keys=True))
