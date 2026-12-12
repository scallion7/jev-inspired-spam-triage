"""One causal admission rule shared by the validation replay and online service."""
from fractions import Fraction

import numpy as np


def validation_radius(scores, budget, fast_cut):
    """Fit the uncertainty band on development traffic only."""
    distances = np.abs(np.asarray(scores) - fast_cut)
    if distances.ndim != 1 or not len(distances) or not np.isfinite(distances).all():
        raise ValueError("Expected finite development scores")
    # The all-expert endpoint must cover even scores beyond the observed range.
    if budget in (0, 1):
        return float(budget)
    return float(np.quantile(distances, budget))


class Admission:
    """Reserve at most floor(budget * prefix_length) calls per fixed window.

    Reservations are never refunded, including when the caller times out. A partial
    final window is therefore safe even when we do not know where the stream ends.
    """
    def __init__(self, budget, window, fast_cut):
        if (type(window) is not int or window < 1 or not 0 <= budget <= 1
                or not 0 <= fast_cut <= 1):
            raise ValueError("Invalid budget, window or fast threshold")
        share = Fraction(str(budget))
        self.num, self.den = share.numerator, share.denominator
        self.window, self.fast_cut = window, fast_cut
        self.seen = self.reserved = self.used = 0

    def reserve(self, score, radius):
        if not 0 <= score <= 1 or not 0 <= radius <= 1:
            raise ValueError("Invalid probability or uncertainty radius")
        offset = self.seen % self.window
        if offset == 0:
            self.used = 0
        self.seen += 1
        if abs(score - self.fast_cut) > radius or self.used >= (offset + 1) * self.num // self.den:
            return False
        self.used += 1
        self.reserved += 1
        return True


def routed_mask(scores, budget, fast_cut, radius, window):
    gate = Admission(budget, window, fast_cut)
    return np.fromiter((gate.reserve(p, radius) for p in scores), dtype=bool, count=len(scores))
