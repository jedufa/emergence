"""Four histories per controller, with a pair of questions on separate forks."""

from itertools import product

from ..reversal.census import check

CUES = {'level': ((24, 24), (72, 72)), 'order': ((24, 72), (72, 24))}
GAPS = (6, 7)
# Axes: cue first (0=A), consequence first (0=high), question (0=A).
HISTORIES = tuple(product(range(2), repeat=2))
QUESTIONS = tuple(product(range(2), repeat=3))


def history(cues, first, low_first, gap):
    r, s = ((84, 12), (12, 84))[low_first]
    return (*cues[first], r, 48, *cues[1-first], s) + (48,) * gap


def target(first, low_first, question):
    high_cue = first if not low_first else 1-first
    return 5 if question == high_cue else 0


TARGETS = tuple(target(*case) for case in QUESTIONS)


def measure(winners, unique):
    """Count changes when only the consequence order is switched, HL to LH."""
    check(len(winners) == len(unique) == 8 and all(w in range(7) for w in winners),
          'wrong answer count or action')
    hits = [a == b for a, b in zip(winners, TARGETS)]
    changed, to_gather, to_rest = 0, 0, 0
    unique_changes, unique_pairs = 0, 0
    for first, query in product(range(2), repeat=2):
        # Fixed cue order and fixed question. These two answers must swap.
        i = QUESTIONS.index((first, 0, query))
        j = QUESTIONS.index((first, 1, query))
        changed += winners[i] != winners[j]
        unique_changes += unique[i] and unique[j] and winners[i] != winners[j]
        if hits[i] and hits[j]:
            unique_pairs += unique[i] and unique[j]
            if winners[j] == 5:
                to_gather += 1
            else:
                to_rest += 1
    counts = dict(queries=8, comparisons=4, correct=sum(hits), unique=sum(unique),
                  unique_correct=sum(hit and u for hit, u in zip(hits, unique)),
                  changed=changed, correct_pairs=to_gather+to_rest,
                  unique_changes=unique_changes, unique_correct_pairs=unique_pairs,
                  correct_to_gather=to_gather, correct_to_rest=to_rest)
    flags = dict(changed=changed > 0, correct_pair=to_gather + to_rest > 0,
                 unique_change=unique_changes > 0, unique_correct_pair=unique_pairs > 0,
                 correct_to_gather=to_gather > 0, correct_to_rest=to_rest > 0,
                 both_directions=min(to_gather, to_rest) > 0,
                 above_four=sum(hits) > 4, unique_above_four=counts['unique_correct'] > 4,
                 all_unique=all(unique), complete=all(hits), strict=all(hits) and all(unique))
    check(counts['correct'] <= 4 + counts['correct_pairs']
          and counts['correct_pairs'] <= changed <= 4, 'inconsistent pairs')
    return counts, flags


def controls():
    """Enumerate all seven-action truth tables on each restricted observation."""
    limits = {}
    for name, axes in (('query', (2,)), ('cue_order', (0,)), ('reward_order', (1,)),
                       ('cue_order_query', (0, 2)), ('reward_order_query', (1, 2)),
                       ('no_query', (0, 1))):
        keys = [tuple(case[i] for i in axes) for case in QUESTIONS]
        labels = sorted(set(keys))
        cells = [labels.index(key) for key in keys]
        best = max(sum(policy[i] == t for i, t in zip(cells, TARGETS))
                   for policy in product(range(7), repeat=len(labels)))
        check(best == 4, 'shortcut score')
        limits[name] = best

    positive = {}
    for name, cues in CUES.items():
        positive[name] = {}
        for gap in GAPS:
            answers = []
            for first, low_first in HISTORIES:
                stream = history(cues, first, low_first, gap)
                # Key only by the two observed readings, independent of the target.
                memory = {stream[i:i+2]: stream[i+2] for i in (0, 4)}
                answers.extend(5 if memory[cue] == 84 else 0 for cue in cues)
            counts, flags = measure(answers, [True]*8)
            check(flags['strict'] and counts['correct_pairs'] == 4, 'indexed memory')
            positive[name][str(gap)] = counts['correct']
    return dict(shortcut_maxima=limits, indexed_memory=positive)
