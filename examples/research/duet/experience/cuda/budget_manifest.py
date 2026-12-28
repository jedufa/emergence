"""Frozen questions for the W32 vector4 budgeted campaign.

All challenges use the native two-phase habitat with the energy sensor only.
The first experiment estimates a field effect within one previously selected
lineage. All other experiments use fresh origins and four fields per origin.
An arm is (growth mode, inheritance law, fork intervention).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    source: str
    arms: tuple
    # Positive weights minus negative weights in the primary survival contrast.
    weights: tuple
    fixed_origin: int | None = None


INTACT = (1, 0, 0)
THIRD = (1, 0, 2)
OTHER = (1, 0, 3)
READING = (1, 0, 4)
STUDIES = (
    Experiment(
        "lineage",
        "Within selected copy lineage 3957669562, does withdrawing "
        "third-row wiring reduce survival more than withdrawing other marked wiring?",
        "duplication/lineage/phase/README.md",
        (INTACT, THIRD, OTHER, READING),
        (0, -1, 1, 0),
        3957669562,
    ),
    Experiment(
        "row-specificity",
        "Does the survival cost of third-row versus other-row "
        "withdrawal differ between copied and freshly signed wiring?",
        "duplication/lineage/README.md",
        (INTACT, THIRD, OTHER, (2, 0, 0), (2, 0, 2), (2, 0, 3)),
        (0, -1, 1, 0, 1, -1),
    ),
    Experiment(
        "reading-transmission",
        "Does switching individual inherited rows change "
        "the survival cost of substituting the older energy reading?",
        "duplication/feedback/timing/README.md",
        (INTACT, READING, (1, 2, 0), (1, 2, 4)),
        (1, -1, -1, 1),
    ),
    Experiment(
        "inheritance",
        "Does independent row switching change survival compared "
        "with switching rows together, after development with signed copies?",
        "duplication/lineage/natural/README.md",
        (INTACT, (1, 2, 0), (1, 3, 0), (1, 4, 0)),
        (0, 1, -1, 0),
    ),
    Experiment(
        "joint-withdrawal",
        "Does the survival loss from clearing all marked wiring "
        "exceed the sum of the losses from clearing each subset separately?",
        "duplication/withdrawal/README.md",
        (INTACT, (1, 0, 1), THIRD, OTHER),
        (-1, -1, 1, 1),
    ),
)
