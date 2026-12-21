"""How often do two raters agree, beyond what luck would give them?

Plain accuracy flatters a judge: if 90% of claims are supported, a judge that always says
"supported" is right 90% of the time. Cohen's kappa subtracts the agreement you would get by
chance, so that judge scores 0. 1 is perfect agreement, below 0 is worse than chance.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Rating:
    """One item, labelled by a person and by the judge."""

    expected: str
    got: str
    group: Hashable = None  # items about the same document share a group
    text: str = ""


@dataclass(frozen=True)
class Agreement:
    items: int
    agreed: int
    kappa: float | None  # None when both raters used one and the same label for everything
    low: float | None  # 95% interval; None when it can't be estimated
    high: float | None
    confusion: dict[str, dict[str, int]]  # confusion[expected][got]

    @property
    def accuracy(self) -> float:
        return self.agreed / self.items


def cohens_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """(observed - chance) / (1 - chance), or None if there was no way to disagree."""
    if not pairs:
        raise ValueError("kappa needs at least one pair of labels")
    n = len(pairs)
    # Whole numbers until the last step, so perfect agreement is exactly 1.
    observed = sum(a == b for a, b in pairs) * n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(count * second[label] for label, count in first.items())
    return None if chance == n * n else (observed - chance) / (n * n - chance)


def agreement(ratings: Sequence[Rating], *, samples: int = 2000, seed: int = 0) -> Agreement:
    """Kappa with a 95% bootstrap interval.

    The bootstrap redraws whole groups, not single items: four claims about one document are
    not four independent pieces of evidence, and pretending they are makes the interval too narrow.
    """
    pairs = [(r.expected, r.got) for r in ratings]
    kappa = cohens_kappa(pairs)
    confusion: dict[str, dict[str, int]] = {}
    for expected, got in pairs:
        row = confusion.setdefault(expected, {})
        row[got] = row.get(got, 0) + 1
    agreed = sum(a == b for a, b in pairs)

    low = high = None
    groups: dict[Hashable, list[tuple[str, str]]] = {}
    for index, rating in enumerate(ratings):
        key = ("item", index) if rating.group is None else ("group", rating.group)
        groups.setdefault(key, []).append((rating.expected, rating.got))
    # With no mistakes every redraw is perfect too, and "1.00 to 1.00" would claim a certainty
    # that a small sample can't give.
    if kappa is not None and agreed < len(pairs) and len(groups) > 1:
        rng, clusters = random.Random(seed), list(groups.values())
        draws = []
        for _ in range(samples):
            drawn = [pair for cluster in rng.choices(clusters, k=len(clusters)) for pair in cluster]
            if (value := cohens_kappa(drawn)) is not None:
                draws.append(value)
        draws.sort()
        if draws:
            low, high = draws[int(0.025 * (len(draws) - 1))], draws[round(0.975 * (len(draws) - 1))]
    return Agreement(len(pairs), agreed, kappa, low, high, confusion)
