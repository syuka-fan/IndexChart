import unittest
from dataclasses import replace
from datetime import date

from scripts.build_chart import conditions, demo_bars, snapshot
from scripts.indicators import (
    Bar, Line, PERIODS, channel, confirmed_pivot, daily_channels, filter_pivots,
    moving_averages, select_line, wilder_atr,
)


class IndicatorTests(unittest.TestCase):
    bar = Bar(date(2026, 1, 1), 10, 11, 9, 10, None)

    def test_sma_warmup_and_rolling_window(self):
        values = moving_averages([replace(self.bar, close=i) for i in range(1, 202)])
        for n in PERIODS:
            self.assertIsNone(values[n-2][n])
            self.assertEqual(values[n-1][n], (n+1)/2)
            self.assertEqual(values[n][n], (n+3)/2)

    def test_atr_gap_and_reseed(self):
        bars = [self.bar]*14 + [replace(self.bar, high=26, low=20, close=22),
                               replace(self.bar, high=None)] + [self.bar]*14
        atr = wilder_atr(bars)
        self.assertEqual(atr[:15], [None]*13 + [2, 3])
        self.assertEqual(atr[15:], [None]*14 + [2])

    def test_pivot_confirmation_and_ties(self):
        bars = [self.bar]*11
        bars[5] = replace(self.bar, high=15)
        self.assertIsNone(confirmed_pivot(bars, 9))
        self.assertEqual(confirmed_pivot(bars, 10), (5, 1, 15))
        bars[10] = bars[5]
        self.assertIsNone(confirmed_pivot(bars, 10))

    def test_extreme_and_atr_cutoff(self):
        points = [(1, 1, 10), (2, 1, 11), (4, -1, 9)]
        self.assertEqual(filter_pivots(points, [2]*5), points[1:])
        self.assertEqual(filter_pivots(points, [2.01]*5), [])

    def test_close_between_anchors_and_fixed_tolerance(self):
        for side in (1, -1):
            points = [(0, side, 10), (10, side, 10)]
            bars = [self.bar]*12
            atr = [2]*11+[20]
            def choose():
                return select_line(points, side, bars, atr, 11, None, {})
            bars[4] = replace(self.bar, close=10+side)
            self.assertIsNotNone(choose())
            bars[4] = replace(self.bar, close=10+1.01*side)
            self.assertIsNone(choose())
            bars[4] = self.bar
            bars[11] = replace(self.bar, close=10+1.01*side)
            self.assertIsNone(choose())

    def test_retention_and_breach(self):
        points = [(i, 1, 11) for i in (0, 10, 20)]
        bars = [self.bar]*22
        checked = {}
        previous = Line(0, 10, 11, 0, 1)
        def choose(day, old):
            return select_line(points, 1, bars, [2]*22, day, old, checked)
        self.assertEqual(choose(20, None).b, 20)
        self.assertEqual(choose(20, previous), previous)
        bars[21] = replace(self.bar, close=12.01)
        self.assertIsNone(choose(21, previous))

    def test_readme_channels(self):
        def line(m):
            return Line(0, 10, 10, m, 1)
        for r, s, expected in [(.8, .6, 'up'), (-.4, -.6, 'down'),
                               (.8, .4, 'mismatch'), (.32, .32, 'sideways'),
                               (-.4, -.8, 'mismatch'), (0, 0, 'sideways'),
                               (-.2, .2, 'converging'), (.2, -.2, 'diverging'),
                               (0, .4, 'converging'), (.4, 0, 'diverging'),
                               (.32, .48, 'converging'), (.48, .32, 'diverging')]:
            self.assertEqual(channel(line(r), line(s), 40), expected)
        self.assertIsNone(channel(line(1), line(1), 0))
        self.assertIsNone(channel(None, line(1), 10))

    def test_stats_use_only_completed_sma_observations(self):
        rows = snapshot([self.bar]*201)
        for n in PERIODS:
            key = f'equal{n}'
            self.assertNotIn(key, rows[n-2]['matches'])
            self.assertEqual(rows[n-1]['stats'][key], [0, None, None, 0])
            self.assertEqual(rows[-1]['stats'][key], [201-n, 0, 0, 201-n])
        bars = [replace(self.bar, close=x) for x in (10, 10, 10, 10, 11, 9, 12)]
        row = snapshot(bars)[-1]
        self.assertEqual(row['matches'], ['all', 'above5'])
        self.assertEqual(row['stats']['above5'], [1, 0, 100, 0])
        self.assertEqual(row['stats']['below5'], [1, 100, 0, 0])

    def test_channel_positions_and_missing_lines(self):
        resistance = Line(0, 10, 12, 0, 1)
        support = Line(0, 10, 9, 0, 1)
        for close, expected in [(8.9, 'underSupport'), (9, 'lower'), (10, 'middle'),
                                (11, 'upper'), (12, 'upper'), (12.1, 'overResistance')]:
            self.assertEqual(list(conditions(close, {}, resistance, support, 'sideways', 10)),
                             ['all', 'sideways', expected])
        self.assertEqual(list(conditions(10, {}, None, support, None, 10)), ['all'])
        self.assertEqual(list(conditions(10, {}, support, resistance, None, 10)), ['all'])
        self.assertEqual(list(conditions(10, {}, resistance, support, None, 10)),
                         ['all', 'middle'])

    def test_channel_counts_use_previous_day(self):
        bars = demo_bars(1)
        results = [b.close-a.close for a, b, (_, _, trend)
                   in zip(bars, bars[1:], daily_channels(bars)) if trend == 'down']
        n = len(results)
        self.assertGreater(n, 0)
        self.assertEqual(snapshot(bars)[-1]['stats']['down'],
                         [n, round(100*sum(x > 0 for x in results)/n, 1),
                          round(100*sum(x < 0 for x in results)/n, 1), results.count(0)])

    def test_direction_samples_are_mutually_exclusive(self):
        bars = demo_bars(2)
        directions = {'up', 'down', 'sideways', 'converging', 'diverging', 'mismatch'}
        rows = snapshot(bars)
        for row in rows:
            matched = directions.intersection(row['matches'])
            self.assertEqual(matched, {row['trend']} if row['trend'] else set())
        expected = sum(r is not None and s is not None
                       for r, s, _ in daily_channels(bars[:-1]))
        stats = rows[-1]['stats']
        self.assertEqual(sum(stats[k][0] for k in directions if k in stats), expected)

    def test_history_has_no_lookahead(self):
        bars = demo_bars(0)
        rows = snapshot(bars)
        self.assertEqual(len(rows), 250)
        self.assertEqual(rows[-21], snapshot(bars[:-20])[-1])
        self.assertEqual(rows[-1]['stats']['all'][0], len(bars)-1)
        self.assertEqual(rows[-1]['trend'], 'up')
        self.assertEqual(list(daily_channels(demo_bars(1)))[-1][2], 'down')
