"""Synthetic detached controllers. Each row reads x first, then A' through its own past."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Circuit:
    rows: tuple
    vote: tuple

    def strands(self):
        """One physical strand and one empty strand under the archived zero floor."""
        n = len(self.rows)
        if not 0 < n <= 6 or len(self.vote) != n:
            raise ValueError('width')
        left = [0] * (n * (n+9))
        for i, (row, w) in enumerate(zip(self.rows, self.vote, strict=True)):
            if (len(row) != i+2 or any(type(a) is not int or abs(a) > 1 for a in row)
                    or type(w) is not int or abs(w) > 3):
                raise ValueError('allele')
            k = i*(i+9)
            left[k] = row[0]
            left[k+2] = -w   # rest
            left[k+7] = w    # gather
            for j, a in enumerate(row[1:]):
                left[k+9+2*j] = a
        return tuple(left), ()

    def signed(self, state):
        return sum(w*((x > 0) - (x < 0)) for w, x in zip(self.vote, state, strict=True))

    def step(self, old, reading, diagonal=True):
        if (len(old) != len(self.rows) or not 1 <= reading <= 1023
                or any(abs(v) > 1023 for v in old)):
            raise ValueError('bad input')
        out = []
        for i, row in enumerate(self.rows):
            weights = row if diagonal else row[:-1]
            raw = sum(a*v for a, v in zip(weights, (reading, *old[:i+int(diagonal)]), strict=True))
            out.append(max(-1023, min(1023, raw)))
        return tuple(out)


SHORT = Circuit(((1, 0), (0, 1, 0), (0, 0, 1, 0),
                 (1, 1, -1, -1, 0), (1, -1, 1, -1, 0, 0), (-1, 1, 1, -1, 0, 0, 0)),
                (0, 0, 0, 1, 1, 1))
ORDER = Circuit(((1, -1), (0, 1, 1), (1, 0, 1, -1),
                 (1, 0, -1, 0, -1), (0, 0, 0, 1, 0, 0), (0, 0, 0, 0, 1, 0, 0)),
                (-2, 1, 2, 2, -2, -2))
# Single-gap level prototype from the bank search, retained for transparency.
LEVEL = Circuit(((1, 0), (1, 1, 1), (1, 0, 1, 1),
                 (0, 1, 0, 0, -1), (1, -1, 1, -1, 0, -1), (1, 1, 1, -1, 0, 0, -1)),
                (0, 0, 0, -1, -1, 1))
# Drop the unused first row of the order seed. Its last row merely copied A.
SEED = Circuit(ORDER.rows[:4], (-1, 0, 1, 1))
TIES = Circuit(ORDER.rows, (0,) * 6)
