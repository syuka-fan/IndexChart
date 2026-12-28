from datetime import date, timedelta
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from scripts import research_auroc as rank
    from scripts.build_chart import demo_bars


@unittest.skipIf(np is None, 'AUROC research requires NumPy')
class RankingTests(unittest.TestCase):
    def test_closed_sessions_for_each_market(self):
        bars = demo_bars(0)
        days = [b.day for b in bars]
        other = [(days, bars, rank.returns(bars))]
        fri, mon = days[-2:]
        self.assertEqual((fri.weekday(), mon.weekday()), (4, 0))
        kr = rank.overnight_features(other, True, fri, mon)
        us = rank.overnight_features(other, False, fri, mon)
        self.assertAlmostEqual(kr[0], 100*(bars[-2].close/bars[-3].close-1))
        self.assertAlmostEqual(us[0], 100*(bars[-1].close/bars[-2].close-1))
        np.testing.assert_array_equal(rank.overnight_features(other, True, fri+timedelta(days=1), mon), 0)
        holiday = rank.overnight_features(other, True, days[-3], mon)
        self.assertAlmostEqual(holiday[0], 100*(bars[-2].close/bars[-4].close-1))

    def test_pairwise_fit_matches_explicit_pairs(self):
        x = np.array([[1., 5.], [2., 9.], [6., 8.], [3., 7.]])
        y = np.array([0, 1, 2, 0])
        z = (x-x.mean(axis=0))/x.std(axis=0)
        d = np.array([a-b for a in z[y==0] for b in z[y!=0]])
        w = np.linalg.solve(d.T@d/len(d)+np.eye(2), d.mean(axis=0))
        np.testing.assert_allclose(rank.pair_rank(x,y,x), z@w)

    def test_later_targets_and_foreign_session_cannot_change_close_scores(self):
        rng = np.random.default_rng(12)
        n = 380
        start = rank.TEST - timedelta(days=300)
        days = np.array([start+timedelta(days=i) for i in range(n)])
        y = rng.integers(2, size=n)
        x = rng.normal(size=(n, 4))
        overseas = rng.normal(size=(n,10))
        def run():
            return rank.scores(days,y,x[:,0],x[:,1],x,overseas)[2]
        initial = run()
        y[300:] = 1-y[300:]
        x[301:] *= 20
        overseas[300:] *= -10
        later = run()
        for key in rank.CLOSE:
            self.assertAlmostEqual(initial[key][0], later[key][0])
        self.assertNotEqual(initial['peer'][0],later['peer'][0])

    def test_local_selection_ignores_evaluation_outcomes(self):
        days = np.array([date(y, 1, 1) for y in (2019, 2020, 2022, 2023)])
        y = np.array([0, 1, 0, 1])
        p = np.array([.9, .1, .3, .4])
        data = {'kospi': (days, y, {'a':p, 'b':1-p}),
                'kosdaq': (days, y, {'a':1-p, 'b':p})}
        winners = rank.choose(data, ['a', 'b'])[2]
        self.assertEqual(winners, {'kospi':'a', 'kosdaq':'b'})
        y[2:] = 1-y[2:]
        self.assertEqual(winners, rank.choose(data, ['a', 'b'])[2])
