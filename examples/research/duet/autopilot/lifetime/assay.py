"""Deterministic individual learning probe and observer, not a simulator adapter."""
from dataclasses import dataclass
from random import Random

WINDOW = 18
CATEGORIES = ("learner", "random", "fixed", "cue-fixed", "periodic", "wsls", "finite")
BRANCHES = ("informative", "sham", "reset", "uninformative", "unchanged")


def check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Event:
    phase: int
    cue: int | None
    target: int | None
    reset: bool = False


@dataclass(frozen=True)
class Observation:
    tick: int
    uid: int
    alive: bool
    cue: int | None
    choice: int | None
    feedback: int
    births: int = 0
    mutations: int = 0


def plan(seed, family, unchanged=False):
    """Three phases, four balanced cues per family, randomized hidden mappings."""
    check(type(seed) is int and seed >= 0 and family in (0, 1), "assignment")
    rng = Random(seed*17+family)
    cues = tuple(range(4*family, 4*family+4))
    mapping = [rng.randrange(2) for _ in cues]
    events = []
    for phase in range(3):
        if phase and not unchanged:
            while True:
                candidate = [rng.randrange(2) for _ in cues]
                if sum(x!=y for x,y in zip(candidate,mapping))>=2:
                    break
            mapping = candidate
        # Cue order/gaps have independent random streams from the mappings.
        order = Random(seed*101+family*19+phase*313)
        for _ in range(order.randrange(2,8)):
            events.append(Event(phase,None,None))
        for block in range(4):
            if block==2:
                for _ in range(order.randrange(20,29)):
                    events.append(Event(phase,None,None))
            perm = list(cues)
            order.shuffle(perm)
            for i,cue in enumerate(perm):
                events.append(Event(phase,cue,mapping[cue-cues[0]],block==2 and i==0))
    check(len(events)<=256, "lifetime budget")
    return tuple(events)


class Fixture:
    """Only cue, tick progression and received feedback reach the policy."""
    def __init__(self, kind, seed):
        check(kind in CATEGORIES, "unknown fixture")
        self.kind, self.rng = kind, Random(seed)
        self.memo, self.last, self.tick = {}, 0, -1

    def reset(self):
        self.memo.clear()
        self.last = 0

    def step(self, cue):
        self.tick += 1
        if cue is None:
            return None
        k = self.kind
        if k=="learner" or k=="finite":
            previous = self.memo.get(cue)
            if previous is not None and (k=="learner" or self.tick-previous[1]<=WINDOW):
                return previous[0]
            return self.rng.randrange(2)
        if k=="random":
            return self.rng.randrange(2)
        if k=="fixed":
            return 0
        if k=="cue-fixed":
            return cue%2
        if k=="periodic":
            return (self.tick//4)%2
        return self.last

    def feedback(self, cue, choice, value):
        if cue is None:
            return
        best = choice if value>0 else 1-choice
        if self.kind in ("learner","finite"):
            self.memo[cue] = best,self.tick
        self.last = best


def simulate(seed, family, kind, branch, yoked=None):
    """Synthetic fixture runner; reset is experimental, never revealed as a cue."""
    check(branch in BRANCHES, "branch")
    events = plan(seed,family,branch=="unchanged")
    fixture = Fixture(kind,seed*29+family)
    trace = []
    for tick,event in enumerate(events):
        if branch=="reset" and event.reset:
            fixture.reset()
        choice = fixture.step(event.cue)
        value = 0 if choice is None else (1 if choice==event.target else -1)
        if branch=="uninformative" and event.cue is not None:
            check(yoked is not None and tick in yoked, "missing yoked feedback")
            value = yoked[tick]
        fixture.feedback(event.cue,choice,value)
        trace.append(Observation(tick,1,True,event.cue,choice,value))
    return trace


def feedback_yoke(events, trace, seed):
    """Permute informative feedback within each phase; exactly preserve its counts."""
    rng = Random(seed)
    result = {}
    for phase in range(3):
        ticks = [i for i,e in enumerate(events) if e.phase==phase and e.cue is not None]
        values = [trace[i].feedback for i in ticks]
        check(all(x in (-1,1) for x in values), "yoke requires complete exposure")
        rng.shuffle(values)
        result.update(zip(ticks,values))
    return result


def measure(events, trace, *, fake=None):
    """Strict origin-local coverage; deaths retain all scheduled opportunities."""
    check(len(events)==len(trace) and len(trace)>0, "missing tick observation")
    uid = trace[0].uid
    check(type(uid) is int and uid>0, "identity")
    phases = [[] for _ in range(3)]
    exposure = [0]*3
    alive = True
    for i,(event,row) in enumerate(zip(events,trace,strict=True)):
        check(row.tick==i and row.uid==uid and row.cue==event.cue, "identity, tick or cue drift")
        check(type(row.alive) is bool and (alive or not row.alive), "resurrection")
        check(row.births==row.mutations==0, "reproduction or mutation")
        alive = row.alive
        if event.cue is None or not alive:
            check(row.choice is None and row.feedback==0, "unscheduled/dead action")
        else:
            check(type(row.choice) is int and row.choice in (0,1), "invalid choice")
            check(row.feedback == ((1 if row.choice==event.target else -1)
                                   if fake is None else fake[i]), "feedback drift")
            exposure[event.phase]+=1
        if event.cue is not None:
            phases[event.phase].append(int(alive and row.choice==event.target))
    check(all(len(p)==16 for p in phases), "opportunity coverage")
    return dict(uid=uid,exposure=exposure,correct=[sum(p) for p in phases],
                late=[sum(p[8:]) for p in phases],
                retention=[sum(p[8:12]) for p in phases],
                net=[2*sum(p)-n for p,n in zip(phases,exposure)],
                dead=not alive)


def evaluate(seed, family, kind):
    events = plan(seed,family)
    raw = {b:simulate(seed,family,kind,b) for b in BRANCHES if b!="uninformative"}
    fake = feedback_yoke(events,raw["informative"],seed*37+family)
    raw["uninformative"] = simulate(seed,family,kind,"uninformative",fake)
    scores = {b:measure(plan(seed,family,b=="unchanged"),trace,
                        fake=fake if b=="uninformative" else None)
              for b,trace in raw.items()}
    check(raw["informative"]==raw["sham"],"sham drift")
    return scores


def candidate(scores):
    """Pilot only: rule-driven assessment, never a breeding or selection signal."""
    yes,no,reset = (scores[b] for b in ("informative","uninformative","reset"))
    return (yes["exposure"]==[16,16,16]
            and all(yes["correct"][p]>=12 and yes["late"][p]>=6 and yes["net"][p]>0 for p in (1,2))
            and sum(yes["correct"][p]-no["correct"][p] for p in (1,2))>=4
            and sum(yes["retention"][p]-reset["retention"][p] for p in (1,2))>=2)
