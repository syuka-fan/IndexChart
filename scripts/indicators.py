"""Daily indicators, replayed in trading order so corrections also update retained lines."""

from collections import deque
from dataclasses import dataclass
from datetime import date
from math import fsum, isclose
from typing import Optional

PERIODS = (5, 20, 60, 120, 200)
WINDOW = 250
RADIUS = 5


@dataclass(frozen=True)
class Bar:
    day: date
    open: Optional[float]
    high: Optional[float]
    low: Optional[float]
    close: float
    volume: Optional[int]


def moving_averages(bars):
    closes = [bar.close for bar in bars]
    return [{n: fsum(closes[end-n:end]) / n if end >= n else None for n in PERIODS}
            for end in range(1, len(bars) + 1)]


def wilder_atr(bars, period=14):
    seed = []
    atr = None
    values = []
    for i, bar in enumerate(bars):
        if bar.high is None or bar.low is None:
            seed.clear()
            atr = None
        else:
            prior = bars[i-1].close if i else bar.close
            tr = max(bar.high, prior) - min(bar.low, prior)
            if atr is None:
                seed.append(tr)
                if len(seed) == period:
                    atr = fsum(seed) / period
            else:
                atr += (tr - atr) / period
        values.append(atr)
    return values


def confirmed_pivot(bars, today):
    """Compare the middle bar only when its five right neighbors have closed."""
    if today < 2 * RADIUS:
        return None
    i = today - RADIUS
    others = bars[i-RADIUS:i] + bars[i+1:today+1]
    h, low = bars[i].high, bars[i].low
    peak = h is not None and all(b.high is not None and b.high < h for b in others)
    trough = low is not None and all(b.low is not None and b.low > low for b in others)
    if peak == trough:  # No intraday ordering is known for an outside bar.
        return None
    return (i, 1, h) if peak else (i, -1, low)


def filter_pivots(raw, atr):
    pivots = []
    for point in raw:
        i, side, price = point
        if pivots and pivots[-1][1] == side:
            if side * (price - pivots[-1][2]) > 0:
                pivots[-1] = point
        else:
            pivots.append(point)
    excluded = set()
    for (a, _, x), (b, _, y) in zip(pivots, pivots[1:]):
        if atr[b] is None or abs(y - x) < atr[b]:
            excluded.update((a, b))
    return [p for p in pivots if p[0] not in excluded]


@dataclass(frozen=True)
class Line:
    a: int
    b: int
    price: float
    slope: float
    tolerance: float

    def at(self, t):
        return self.price + (t - self.a) * self.slope


def select_line(points, side, bars, atr, today, previous, checked):
    # Cache the last validated close per pair. A breach is permanent for that pair.
    candidates = {}
    for j, (b, _, y) in enumerate(points):
        if atr[b] is None:
            continue
        for a, _, x in points[:j]:
            if b - a < 10:
                continue
            key = (a, b)
            last = checked.get(key, a - 1)
            if last is None:
                continue
            line = Line(a, b, x, (y - x) / (b - a), atr[b] / 2)
            for t in range(last + 1, today + 1):
                if side * (bars[t].close - line.at(t)) > line.tolerance + 1e-10:
                    checked[key] = None
                    break
            else:
                checked[key] = today
                touches = sum(abs(price - line.at(t)) <= line.tolerance + 1e-10
                              for t, _, price in points if t >= a)
                # Integer score in units of 1/(WINDOW-1), for exact 90% comparisons.
                score = 3 * touches * (WINDOW - 1) + (b - a) + (WINDOW - 1 - (today - b))
                candidates[line] = score
    if not candidates:
        return None
    best = max(candidates, key=lambda line: (candidates[line], line.b, -line.a))
    if previous in candidates and candidates[previous] * 10 >= candidates[best] * 9:
        return previous
    return best


def channel(resistance, support, atr):
    if not resistance or not support or not atr:
        return None
    r, s = (50 * line.slope / atr for line in (resistance, support))
    gap = abs(r - s)
    parallel = gap < 0.5 and not isclose(gap, 0.5, abs_tol=1e-12, rel_tol=0)
    if parallel:
        if min(r, s) >= 0.5:
            return 'up'
        if max(r, s) <= -0.5:
            return 'down'
        if max(abs(r), abs(s)) < 0.5:
            return 'sideways'
    elif r * s > 0:
        return 'mismatch'
    # The change in resistance minus support has the sign of r - s.
    return 'converging' if r < s else 'diverging'


def daily_channels(bars):
    atr = wilder_atr(bars)
    raw = deque()
    checked = {}
    resistance = support = None
    for today in range(len(bars)):
        pivot = confirmed_pivot(bars, today)
        if pivot:
            raw.append(pivot)
        if raw and raw[0][0] <= today - WINDOW:
            raw.popleft()
            checked = {k: v for k, v in checked.items() if k[0] > today - WINDOW}
        pivots = filter_pivots(raw, atr)
        highs = [p for p in pivots if p[1] == 1]
        lows = [p for p in pivots if p[1] == -1]
        resistance = select_line(highs, 1, bars, atr, today, resistance, checked)
        support = select_line(lows, -1, bars, atr, today, support, checked)
        yield resistance, support, channel(resistance, support, atr[today])
