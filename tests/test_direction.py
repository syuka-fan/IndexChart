import unittest
from datetime import date, timedelta
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from scripts import research_direction as research
    from scripts.build_chart import demo_bars, snapshot


@unittest.skipIf(np is None, 'NumPy is optional for the direction study')
class DirectionTests(unittest.TestCase):
    def test_cross_market_cutoffs(self):
        days = [date(2026, 1, 1)+timedelta(days=i) for i in range(9)]
        series = (days, list(range(9)))
        data = {s: series for s in research.NAMES}
        self.assertEqual(research.peers('kospi', days[-1], data)[::2], [8, 7, 7])
        self.assertEqual(research.peers('sp500', days[-1], data)[::2], [8, 8, 8])
        self.assertEqual(research.foreign_features(series, days[2]), [0, 0])

    def test_auc_ties_and_flat(self):
        y = np.array([0, 0, 1, 2])
        self.assertEqual(research.auc(y, np.array([.7, .5, .5, .3])), .875)
        self.assertEqual(research.auc(y, np.ones(4)), .5)

    def test_intercept_and_constant_column(self):
        x = np.ones((4, 2))
        p = research.logistic(x, np.array([0, 1, 1, 1]), x)
        np.testing.assert_allclose(p, .75)

    def test_pending_close_matches_replay_without_target(self):
        bars = demo_bars(0)[:215]
        calendar = research.load_elections(research.DATA, 'kr')
        history = {'kospi': ([b.day for b in bars], research.returns(bars))}
        future = list(research.observations(bars, 'kr', calendar, 'kospi', history))
        pending = list(research.observations(bars[:-1], 'kr', calendar, 'kospi', history,
                                             include_pending=True))
        self.assertEqual(pending[-1][:2], (None, None))
        self.assertEqual(len(pending), len(future))
        self.assertEqual(pending[-1][-1], future[-1][-1])

    def test_direction_replay(self):
        bars = demo_bars(2)
        calendar = research.load_elections(research.DATA, 'us')
        history = {'sp500': ([b.day for b in bars], research.returns(bars))}
        records = list(research.observations(bars, 'us', calendar, 'sp500', history))
        chart = snapshot(bars, 'us', calendar)
        for rec, row in zip(records[-249:], chart):
            np.testing.assert_allclose(rec[3], np.array(row['probability']['rates'])/100)
        with patch.object(research, 'WARMUP', 300), patch.object(research, 'TEST', date(2026, 6, 1)):
            _, _, full, _, winner = research.predict(records)
            _, _, partial, _, earlier = research.predict(records[:-30])
            self.assertEqual(earlier, winner)
            for k, values in full.items():
                np.testing.assert_allclose(values.sum(axis=1), 1.)
                self.assertTrue((values >= 0).all())
                np.testing.assert_allclose(values[:-30], partial[k], atol=1e-12)
