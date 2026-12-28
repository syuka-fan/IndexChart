"""Empirical close-to-close frequencies, using only outcomes known at each close."""

import json
from bisect import bisect_right
from math import floor
from datetime import date

EVENTS = {
    'kr': {'presidential': '한국 대선'},
    'us': {'presidential': '미국 대선', 'midterm': '미국 중간선거'},
}


def load_elections(directory, market):
    path = directory / f'{market}_elections.json'
    calendar = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(calendar, dict) or calendar.keys() != EVENTS[market].keys():
        raise ValueError(f'{path}: expected {list(EVENTS[market])}')
    for kind, values in calendar.items():
        if not isinstance(values, list):
            raise ValueError(f'{path}: expected a list for {kind}')
        days = [date.fromisoformat(value) for value in values]
        if len(set(days)) != len(days):
            raise ValueError(f'{path}: duplicate {kind} date')
        calendar[kind] = sorted(days)
    return calendar


class Frequency:
    def __init__(self):
        self.up = self.down = self.flat = 0

    def add(self, change):
        if change > 0:
            self.up += 1
        elif change < 0:
            self.down += 1
        else:
            self.flat += 1

    def summary(self):
        n = self.up + self.down + self.flat
        if not n:
            return [0, None, None, 0]
        return [n, round(100*self.up/n, 1), round(100*self.down/n, 1), self.flat]


# Relative weights, not fitted coefficients. Related signals share a single budget.
WEIGHTS = {'sma': 20, 'channel': 15, 'price': 15, 'volume': 10,
           'period': 10, 'season': 10, 'election': 20}
PRIOR = 100
CYCLE = ('대선 해', '대선 이듬해', '중간선거 해', '대선 전년')


def direction(change):
    return '상승' if change > 0 else '하락' if change < 0 else '보합'


def election_signals(days, market, calendar):
    """Use only elections that have occurred by the latest known close."""
    day = days[-1]
    for kind, events in calendar.items():
        index = bisect_right(events, day)
        if not index:
            continue
        event = events[index-1]
        if event >= days[0] and len(days)-bisect_right(days, event) < 20:
            yield EVENTS[market][kind]+' 후 20거래일 이내'
        if market == 'us' and kind == 'presidential':
            yield CYCLE[(day.year-event.year) % 4]


def daily_conditions(bars, market, calendar):
    """Use only dates and information known at the signal close."""
    previous_side = None
    run = 0
    periods, last_close, completed = {}, {}, {}
    days = []
    for i, bar in enumerate(bars):
        day = bar.day
        days.append(day)
        groups = {'season': ['월화수목금토일'[day.weekday()]+'요일',
                             f'{day.month}월', f'{(day.month-1)//3+1}분기']}
        if i:
            prev = bars[i-1]
            side = direction(bar.close - prev.close)
            groups['price'] = ['전일 대비 '+side]
            run = run+1 if side == previous_side else 1
            previous_side = side
            if side != '보합' and run >= 2:
                length = f'{run}일' if run < 5 else '5일 이상'
                groups['price'].append(f'{length} 연속 {side}')
            if prev.volume is not None and bar.volume is not None:
                change = bar.volume - prev.volume
                groups['volume'] = ['거래량 '+('증가' if change > 0 else '감소' if change < 0 else '동일')]

        # A period is known to be closed when the next one begins.
        for name, period in [('지난주', day.isocalendar()[:2]), ('지난달', (day.year, day.month))]:
            if i and period != periods[name]:
                if name in last_close:
                    completed[name] = name+' '+direction(bars[i-1].close - last_close[name])
                last_close[name] = bars[i-1].close
            periods[name] = period
        groups['period'] = list(completed.values())

        groups['election'] = list(election_signals(days, market, calendar))
        yield groups


def percentages(values):
    """Round to tenths while keeping the displayed sum at 100%."""
    raw = [1000*x/sum(values) for x in values]
    units = [floor(x) for x in raw]
    order = sorted(range(3), key=lambda i: raw[i]-units[i], reverse=True)
    for i in order[:1000-sum(units)]:
        units[i] += 1
    return [x/10 for x in units]


def combine(counts, groups):
    """Shrink each conditional distribution to the market base, then pool by group."""
    base = counts['all']
    total = base.up + base.down + base.flat
    if not total:
        return dict(rates=None, total=0, factors=[])
    prior = [PRIOR*x/total for x in (base.up, base.down, base.flat)]
    scores = [0., 0., 0.]
    factors = []
    for group, keys in groups.items():
        samples = []
        for key in keys:
            sample = counts.get(key)
            if sample is None:
                continue
            n = sample.up + sample.down + sample.flat
            if n:
                samples.append((key, sample, n))
        if not samples:
            continue
        weight = WEIGHTS[group]
        for key, sample, n in samples:
            for i, x in enumerate((sample.up, sample.down, sample.flat)):
                scores[i] += weight/len(samples) * (x+prior[i])/(n+PRIOR)
        factors.append(dict(group=group, weight=weight,
                            signals=[[key, n] for key, _, n in samples]))
    return dict(rates=percentages(scores if factors else prior), total=total, factors=factors)
