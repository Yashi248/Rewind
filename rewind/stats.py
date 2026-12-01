"""Anytime-valid statistics for replay-based attribution.

Each candidate input gets an *e-process*: a running bet against the null
hypothesis "removing this input does not reduce the chance of the harmful
action by more than delta". Under that null the bettor's wealth is a
nonnegative supermartingale, so by Ville's inequality

    P(wealth ever reaches 1/a) <= a,

no matter when we stop. That is what lets Rewind stop replaying as soon as
the evidence is strong, without inflating its error rate.

Across many candidates, the e-Benjamini-Hochberg procedure (Wang & Ramdas,
2022) turns the final e-values into a set of named inputs whose false
discovery rate is at most alpha, under any dependence between candidates
(the candidates share replays, so they are dependent).

Bets use the aGRAPA rule from Waudby-Smith & Ramdas (2023), "Estimating
means of bounded random variables by betting".
"""

from __future__ import annotations

import math
from typing import Hashable, Mapping, TypeVar

K = TypeVar("K", bound=Hashable)


class BettingEProcess:
    """Test H0: E[X_t | past] <= null_mean for observations X_t in [lo, hi]."""

    def __init__(
        self,
        null_mean: float,
        lo: float = -1.0,
        hi: float = 1.0,
        max_bet_fraction: float = 0.8,
        prior_mean: float | None = None,
        prior_weight: float = 1.0,
    ):
        if not lo < null_mean < hi:
            raise ValueError("need lo < null_mean < hi")
        if not 0 < max_bet_fraction < 1:
            raise ValueError("max_bet_fraction must be in (0, 1)")
        self.m = null_mean
        self.lo = lo
        self.hi = hi
        # Wealth factor 1 + lam*(x - m) stays >= 1 - max_bet_fraction > 0.
        self.lam_cap = max_bet_fraction / (null_mean - lo)
        self.prior_mean = (null_mean + hi) / 2 if prior_mean is None else prior_mean
        self.prior_var = ((hi - lo) / 4) ** 2
        self.prior_weight = prior_weight
        self.n = 0
        self._mean = 0.0
        self._m2 = 0.0
        self.log_e = 0.0

    def bet(self) -> float:
        """Predictable bet size: depends only on past observations."""
        w, n = self.prior_weight, self.n
        mu = (w * self.prior_mean + n * self._mean) / (w + n)
        var_data = self._m2 / n if n else 0.0
        var = (w * self.prior_var + n * var_data) / (w + n)
        gap = mu - self.m
        if gap <= 0:
            return 0.0
        return min(gap / (var + gap * gap), self.lam_cap)

    def update(self, x: float) -> float:
        if not self.lo - 1e-12 <= x <= self.hi + 1e-12:
            raise ValueError(f"observation {x} outside [{self.lo}, {self.hi}]")
        lam = self.bet()
        self.log_e += math.log1p(lam * (x - self.m))
        self.n += 1
        delta = x - self._mean
        self._mean += delta / self.n
        self._m2 += delta * (x - self._mean)
        return self.e

    @property
    def e(self) -> float:
        return math.exp(min(self.log_e, 700.0))

    @property
    def mean(self) -> float:
        return self._mean


def ebh_levels(evalues: Mapping[K, float]) -> dict[K, float]:
    """Smallest FDR level at which e-BH would name each hypothesis.

    e-BH at level a names the k* largest e-values, where
    k* = max{k : e_(k) >= n / (a * k)}. So the hypothesis ranked r is named
    at level a iff some k >= r has e_(k) >= n / (a * k); its level is
    min over k >= r of n / (k * e_(k)).
    """
    items = sorted(evalues.items(), key=lambda kv: -kv[1])
    n = len(items)
    levels: dict[K, float] = {}
    running = math.inf
    for rank in range(n, 0, -1):
        key, e = items[rank - 1]
        cand = n / (rank * e) if e > 0 else math.inf
        running = min(running, cand)
        levels[key] = min(1.0, running)
    return levels


def ebh(evalues: Mapping[K, float], alpha: float) -> set[K]:
    return {k for k, level in ebh_levels(evalues).items() if level <= alpha}


def diff_ci(x1: int, n1: int, x2: int, n2: int, z: float = 1.96) -> tuple[float, float]:
    """Agresti-Caffo interval for p1 - p2 (used by the fixed-budget baseline)."""
    p1 = (x1 + 1) / (n1 + 2)
    p2 = (x2 + 1) / (n2 + 2)
    se = math.sqrt(p1 * (1 - p1) / (n1 + 2) + p2 * (1 - p2) / (n2 + 2))
    d = p1 - p2
    return d - z * se, d + z * se
