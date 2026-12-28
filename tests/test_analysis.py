import unittest
from datetime import date
from unittest.mock import patch

from scripts.analyze_history import (add_controls, brier, election_returns, holm, paired_test,
                                     walk)
from scripts.build_chart import DATA, demo_bars, snapshot
from scripts.probabilities import load_elections


class AnalysisTests(unittest.TestCase):
    def test_chart_matches_walk_forward_without_future_data(self):
        data = demo_bars(2)
        calendar = load_elections(DATA, 'us')
        with patch('scripts.analyze_history.WARMUP', 250):
            results = list(walk(data, 'us', calendar))
            self.assertEqual(results[:-40], list(walk(data[:-40], 'us', calendar)))
        chart = snapshot(data, 'us', calendar)
        no_elections = snapshot(data)
        for r, day, after, reduced in zip(results[-249:], chart, data[-249:], no_elections):
            self.assertEqual(r[0], after.day)
            rates = [x/100 for x in day['probability']['rates']]
            y = 0 if after.close > day['c'] else 1 if after.close < day['c'] else 2
            self.assertAlmostEqual(r[1]-r[3]['current'], brier(rates, y))
            reduced_rates = [x/100 for x in reduced['probability']['rates']]
            self.assertAlmostEqual(r[3]['omit_election'], brier(rates, y)-brier(reduced_rates, y))

    def test_adjustment_and_paired_difference(self):
        self.assertEqual(holm({'a': .01, 'b': .012, 'c': .6}),
                         {'a': .03, 'b': .03, 'c': .6})
        self.assertEqual(paired_test([0]*50), (0, 0, 1))
        self.assertAlmostEqual(paired_test([1, -1]*10, lag=0)[1], 1/20**.5)
        self.assertEqual(brier([0, 1, 0], 1), 0)
        self.assertEqual(brier([1, 0, 0], 1), 1)

    def test_election_requires_complete_window(self):
        data = demo_bars(1)
        events = [data[-21].day, data[-20].day]
        results = list(election_returns(data, events))
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0][1][2], 100*(data[-1].close/data[-21].close-1))

    def test_rolling_benchmark_excludes_target(self):
        rows = [(date(2016, 1, 1), 0, 0, {}, None, False)]*60
        rows.append((date(2017, 1, 1), 0, .3, {'risk': .1}, None, True))
        add_controls(rows)
        self.assertAlmostEqual(rows[-1][3]['vs20'], .8)
        self.assertAlmostEqual(rows[-1][3]['vs60'], .8)
