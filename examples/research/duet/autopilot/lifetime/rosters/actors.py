"""Shared paired and full-route verification in bounded actor batches."""
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from .capture import census, check, dev
from .screen import native, q


class Actors:
    def __init__(self, stack, output, build):
        self.programs = []
        self.pending, self.truth = bytearray(), bytearray()
        self.inputs, self.scores = sha256(), sha256()
        self.steps = 0
        if not build:
            return
        src = census.HERE/'actor.cpp'
        extras = ('native.py', 'protocol.py', 'census.py', 'bounds.py', '../persistence.py',
                  '../reversal_review/observer.py', '../rosters/PLAN.md', '../rosters/PAIRS.md',
                  '../rosters/records.py', '../rosters/actors.py', '../rosters/screen.py',
                  '../rosters/run.py')
        for mode in census.BUILDS:
            work = stack.enter_context(tempfile.TemporaryDirectory())
            exe = dev.stress.driver.old.opening.build(Path(work), mode, src, customize=dev.stress.customize)
            output[f'actor-{mode}.sources'] = census.stamp(exe, mode, src, extras)
            self.programs.append(exe)

    def verify(self, message, truth):
        self.inputs.update(message)
        self.scores.update(truth)
        self.steps += truth.count(b'\n')
        if self.programs:
            self.pending.extend(message)
            self.truth.extend(truth)
            if len(self.truth) >= 4 * 1024 * 1024:
                self.flush()

    def flush(self):
        if self.pending:
            for exe in self.programs:
                got = subprocess.check_output([exe], input=bytes(self.pending))
                check(got == self.truth, f'native actor drift in {exe.name}')
            self.pending.clear()
            self.truth.clear()

    def receipt(self):
        self.flush()
        return dict(updates=self.steps, input_sha256=self.inputs.hexdigest(),
                    trace_sha256=self.scores.hexdigest())


def both_histories(plan, cap, actors):
    controller = native.Model(cap)
    segments, branches, forks = [], {}, {}
    for branch in q.HISTORIES:
        actor = native.Actor(controller, False, segments)
        events, forks[branch] = q.play(plan, branch, actor, [])
        q.audit(plan, events, controller.uid, branch, [])
        branches[branch] = q.measure(plan, events, branch)
    probes = q.compare(plan, forks)
    check(len(segments) == 34, 'two parents plus all fresh forks')
    check(sum(len(rows) for _, _, rows in segments) == 2*(192+sum(plan.gaps))+64, 'paired timing')
    actors.verify(*native.encode(controller, segments))
    return dict(branches=branches, probes=probes, screen=q.screen(branches, probes))
