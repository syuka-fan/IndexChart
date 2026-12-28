import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.build_chart import DATA, build, demo_bars, snapshot
from scripts.indicators import Bar
from scripts.probabilities import Frequency, combine, daily_conditions, load_elections


def frequency(up, down, flat=0):
    sample = Frequency()
    sample.up, sample.down, sample.flat = up, down, flat
    return sample


def bars(days):
    return [Bar(day, None, None, None, 100+i, i or None) for i, day in enumerate(days)]


class ProbabilityTests(unittest.TestCase):
    def test_weighted_groups_and_shrinkage(self):
        counts = {'all': frequency(500, 500), 'a': frequency(100, 0),
                  'b': frequency(50, 50), 'c': frequency(0, 100), 'd': frequency(0, 0)}
        # SMA mean = (75% + 50%)/2, volume = 25%, weights 20:10.
        result = combine(counts, {'sma': ['a', 'b'], 'volume': ['c'], 'channel': ['d']})
        self.assertEqual(result['rates'], [50, 50, 0])
        self.assertEqual(len(result['factors']), 2)
        self.assertEqual(result['total'], 1000)
        self.assertEqual(combine(counts, {'sma': ['a']})['rates'], [75, 25, 0])
        counts['a'] = frequency(1, 0)
        self.assertEqual(combine(counts, {'sma': ['a']})['rates'], [50.5, 49.5, 0])

    def test_no_data_fallback_and_rounding(self):
        self.assertIsNone(combine({'all': frequency(0, 0)}, {})['rates'])
        self.assertEqual(combine({'all': frequency(1, 1, 1)}, {})['rates'], [33.4, 33.3, 33.3])
        data = demo_bars(0)
        for row in snapshot(data):
            self.assertAlmostEqual(sum(row['probability']['rates']), 100)

    def test_kr_holiday_and_twentieth_session(self):
        event = date(2025, 6, 3)
        data = bars([event + timedelta(days=i) for i in range(-2, 21) if i])
        signals = list(daily_conditions(data, 'kr', {'presidential': [event]}))
        self.assertFalse(signals[1]['election'])
        self.assertEqual(signals[2]['election'], ['한국 대선 후 20거래일 이내'])
        self.assertTrue(signals[-2]['election'])
        self.assertFalse(signals[-1]['election'])
        self.assertNotIn('volume', signals[1])
        self.assertIn('5일 이상 연속 상승', signals[-1]['price'])

    def test_us_market_calendar_and_no_lookahead(self):
        calendar = load_elections(Path(__file__).resolve().parents[1]/'data', 'us')
        data = demo_bars(2)
        i = next(i for i, b in enumerate(data) if b.day == date(2026, 11, 3))
        signals = list(daily_conditions(data, 'us', calendar))
        self.assertEqual(signals[i-1]['election'], ['중간선거 해'])
        self.assertEqual(signals[i]['election'], ['중간선거 해', '미국 중간선거 후 20거래일 이내'])
        row = snapshot(data, 'us', calendar)[i-len(data)]
        self.assertEqual(row, snapshot(data[:i+1], 'us', calendar)[-1])
        self.assertEqual(row['probability']['total'], i)
        election = next(f for f in row['probability']['factors'] if f['group'] == 'election')
        self.assertEqual([key for key, _ in election['signals']], ['중간선거 해'])

    def test_closed_periods_and_event_contribution(self):
        days = [date(2025, m, 1) for m in range(1, 5)]
        data = bars(days)
        calendar = {'presidential': [days[1]]}
        signals = list(daily_conditions(data, 'kr', calendar))
        self.assertEqual(signals[1]['period'], [])
        self.assertEqual(signals[2]['period'], ['지난주 상승', '지난달 상승'])
        factors = snapshot(data, 'kr', calendar)[-1]['probability']['factors']
        election = next(f for f in factors if f['group'] == 'election')
        self.assertEqual(election['signals'], [['한국 대선 후 20거래일 이내', 2]])

    def test_viewer_data_has_raw_frequencies_and_separate_estimate(self):
        payload = json.loads(build(DATA, demo=True).removeprefix('window.chartData=').strip().removesuffix(';'))
        for i, index in enumerate(payload['indices'].values()):
            data = demo_bars(i)
            row = index['rows'][-1]
            changes = [b.close-a.close for a, b in zip(data, data[1:])]
            n = len(changes)
            self.assertEqual(row['stats']['all'], [
                n, round(100*sum(c > 0 for c in changes)/n, 1),
                round(100*sum(c < 0 for c in changes)/n, 1), changes.count(0)])
            self.assertIn('above5', row['stats'])
            self.assertIn('below5', row['stats'])
            self.assertTrue(set(row['matches']).issubset(row['stats']))
            self.assertEqual(row['probability']['total'], n)
            self.assertAlmostEqual(sum(row['probability']['rates']), 100)

    def test_viewer_omits_election_details_but_keeps_weighted_estimates(self):
        script = build(DATA, demo=True)
        self.assertNotRegex(script, 'election|선거|대선')
        payload = json.loads(script.removeprefix('window.chartData=').strip().removesuffix(';'))
        data = demo_bars(2)
        expected = snapshot(data, 'us', load_elections(DATA, 'us'))
        self.assertTrue(any(f['group'] == 'election' for row in expected
                            for f in row['probability']['factors']))
        actual = payload['indices']['sp500']['rows']
        self.assertEqual([r['probability']['rates'] for r in actual],
                         [r['probability']['rates'] for r in expected])

    def test_duplicate_dates_rejected(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp)/'kr_elections.json').write_text(
                '{"presidential":["2025-06-03","2025-06-03"]}', encoding='utf-8')
            with self.assertRaises(ValueError):
                load_elections(Path(tmp), 'kr')
