from datetime import date, timedelta
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from scripts import research_sessions as rs


@unittest.skipIf(np is None, 'Session analysis requires NumPy')
class SessionStudyTests(unittest.TestCase):
    def test_markets_have_distinct_cutoffs(self):
        days = [date(2025, 6, i) for i in (2, 3, 4, 5)]
        prices = rs.Series(days, [10, 12, 14, 18], [10, 13, 15, 22])
        kr = prices.between(days[1],days[3],True)
        us = prices.between(days[1],days[3],False)
        self.assertAlmostEqual(sum(kr[:2]),100*np.log(15/10))
        self.assertAlmostEqual(sum(us[:2]),100*np.log(22/13))
        self.assertEqual(prices.between(days[1], days[1], True),[0.]*4)

    def test_no_target_open_or_later_label_in_early_scores(self):
        rng = np.random.default_rng(247)
        n = 350
        dates = np.array([rs.old.TEST+timedelta(days=i-300) for i in range(n)])
        y = rng.integers(0, 2, n)
        fields = tuple(rng.normal(size=(n,width)) for width in [3,4,6,10,4])
        gaps, bodies = rng.normal(size=(2,n))
        def scores():
            return rs.predict((dates,y),(*fields,gaps,bodies))[2]
        initial = scores()
        gaps[300:] += 4
        bodies[300:] -= 2
        y[300:] = 1-y[300:]
        after = scores()
        for k in set(rs.CLOSE) | set(rs.PRE) | {rs.LONDON}:
            if k.startswith('previous'):
                continue
            np.testing.assert_allclose(initial[k], after[k])
        self.assertNotEqual(initial['gap'][0],after['gap'][0])

    def test_pending_score_at_refit_boundary(self):
        rng = np.random.default_rng(9)
        start = rs.old.TEST-timedelta(days=300)
        dates = np.array([start+timedelta(days=i) for i in range(364)])
        fields = tuple(rng.normal(size=(364,width)) for width in [3,4,6,10,4])
        labels = rng.integers(0,2,364)
        gap, body = rng.normal(size=(2,364))
        full = rs.predict((dates,labels),(*fields,gap,body))
        for model in ('foreign','blend','two_stage'):
            pending = rs.predict((dates,labels[:-1]),(*fields,gap[:-1],body[:-1]),model)
            np.testing.assert_allclose(pending,full[-1][model])

    def test_london_uses_no_same_day_us_close(self):
        days = [date(2025, 7, i) for i in (1,2,3)]
        london = rs.Series(days,[200,210,220])
        proxy = rs.Series(days,[100,100,100],[100,103,104])
        value = london.london(days[1], days[2], proxy)
        proxy.close[2] = 500
        self.assertEqual(london.london(days[1],days[2],proxy),value)
        self.assertAlmostEqual(value[1],100*np.log(220/210)-100*np.log(103/100))
