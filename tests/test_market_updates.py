import json
import unittest
from datetime import date, datetime, timedelta
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zoneinfo import ZoneInfo

from scripts import download_indices as prices, rank_inputs
from scripts.build_chart import session_data, session_signature

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from scripts import session_probabilities as session


def quotes(symbol, dates, closes):
    stamps = [int(datetime.fromisoformat(d+'T09:00:00+00:00').timestamp()) for d in dates]
    return json.dumps({'chart':{'result':[{'meta':{'symbol':symbol, 'currency':'USD'},
        'timestamp':stamps,'indicators':{'quote':[{'open':[10]*len(stamps),'close':closes}]}}]}})


class MarketTests(unittest.TestCase):
    def test_preopen_download_only_requests_closed_days(self):
        for market,zone,expected in [
            ('pre-kr', prices.SEOUL, {'kr':28,'us':28}),
            ('pre-us', prices.NEW_YORK, {'kr':29,'jp':29,'hk':29,'us':28}),
        ]:
            now = datetime(2026,12,29,8,25,tzinfo=zone)
            with TemporaryDirectory() as d, patch.object(prices,'update',return_value={date(2026,12,28):['1']}) as update, \
                    patch.object(rank_inputs,'stage',return_value=None) as stage:
                prices.run(market,Path(d),False,now)
                self.assertEqual({c.args[0]:c.args[2] for c in update.call_args_list},
                                 {s:date(2026,12,day) for m,day in expected.items() for s in prices.MARKETS.get(m,())})
                self.assertEqual({c.args[0]:c.args[3] for c in stage.call_args_list},
                                 {s:date(2026,12,day) for m,day in expected.items() for s in rank_inputs.AUX[m]})

    def test_open_bar_in_saved_history_is_rejected(self):
        with TemporaryDirectory() as d:
            path = Path(d)/'kospi.csv'
            path.write_text('date,open,high,low,close,volume\n2026-12-29,1,2,1,2,10\n')
            with self.assertRaisesRegex(ValueError,'past the close cutoff'):
                prices.run('kr', Path(d),False,datetime(2026,12,29,12,tzinfo=prices.SEOUL))

    def test_boundaries_and_daylight_saving(self):
        for market,(zone,h,m) in rank_inputs.HOURS.items():
            for month in (1,7):
                instant = datetime(2026,month,8,h,m,tzinfo=ZoneInfo(zone)).astimezone(prices.SEOUL)
                self.assertEqual(prices.cutoff(market,instant),date(2026,month,8))
                self.assertEqual(prices.cutoff(market,instant-timedelta(minutes=1)),date(2026,month,7))
        for month, hour in ((1,1),(7,0)):
            instant = datetime(2026,month,9,hour,45,tzinfo=prices.SEOUL)
            self.assertEqual(prices.cutoff('uk',instant),date(2026,month,8))
            self.assertEqual(prices.cutoff('uk',instant-timedelta(minutes=1)),date(2026,month,7))

    def test_london_closes_and_staged_failure(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            old = 'date,open,close\n2026-12-24,10.0,15.0\n'
            paths = [directory/f'{name}.csv' for name in ('cspx','cndx')]
            for path in paths:
                path.write_text(old)
            now = datetime(2026,12,28,16,20,tzinfo=ZoneInfo('Europe/London'))
            days = ['2026-12-24','2026-12-28']
            good = quotes('CSPX.L',days,[12,16])
            with patch.object(prices,'fetch',side_effect=[good,quotes('CNDX.L',days,[None,14])]):
                with self.assertRaises(ValueError):
                    prices.run('uk',directory,False,now)
            self.assertEqual(paths[0].read_text(),old)
            with patch.object(prices,'fetch',side_effect=[good,quotes('CNDX.L',days,[12,15])]):
                prices.run('uk',directory,False,now)
            for path in paths:
                self.assertEqual(path.read_text(),old.replace('15.0','12.0'))

    def test_japan_fallback_only_matches_exact_date(self):
        day = date(2026,12,28)
        source = quotes('^N225',[str(day)],[None])
        def fetch(url):
            if 'fred' in url:
                return 'observation_date,NIKKEI225\n2026-12-25,16\n2026-12-28,17\n'
            return source
        self.assertEqual(rank_inputs.download('n225',day,day,fetch),{day:(10,17)})

    def test_changed_prices_hide_stale_session(self):
        with TemporaryDirectory() as d:
            directory = Path(d)
            for s in ('kospi','kosdaq','sp500','ixic','ewy','sox','hsi','n225'):
                (directory/f'{s}.csv').write_text('one')
            payload = dict(signature=session_signature(directory),indices={'kospi':{}})
            (directory/'session_probabilities.json').write_text(json.dumps(payload))
            self.assertEqual(session_data(directory),payload['indices'])
            (directory/'ewy.csv').write_text('two')
            self.assertEqual(session_data(directory),{})


@unittest.skipIf(np is None, 'Session calibration needs NumPy')
class CalibrationTests(unittest.TestCase):
    def test_only_resolved_labels_can_change_calibration(self):
        rng = np.random.default_rng(10)
        y = rng.integers(0,3,400)
        scores = rng.normal(size=401)
        p = session.calibrate(scores,y,300)
        np.testing.assert_allclose(p.sum(axis=1),1)
        self.assertEqual(len(p),101)
        y[300:] = 1
        np.testing.assert_allclose(p[:63],session.calibrate(scores,y,300)[:63])

    def test_wait_for_last_foreign_session(self):
        d = date(2026,12,28)
        now = datetime(2026,12,28,16,50,tzinfo=prices.SEOUL)
        self.assertIsNone(session.overseas_end('us',[d]*4,now))
        self.assertEqual(session.overseas_end('us',[d]*4,now+timedelta(hours=1)),d)
        self.assertIsNone(session.overseas_end('kr',[d]*4,now))
        morning = now+timedelta(hours=15)
        self.assertEqual(session.overseas_end('kr',[d]*4,morning),d+timedelta(days=1))
        self.assertIsNone(session.overseas_end('kr',[d,d,d,d-timedelta(days=1)],morning))


@unittest.skipUnless(np is not None and find_spec('exchange_calendars'), 'Install requirements.txt')
class ForecastWindowTests(unittest.TestCase):
    def test_forecast_locks_at_local_open_and_advances_after_close(self):
        for symbol,zone,hour,minute in [('kospi',prices.SEOUL,9,0),('ixic',prices.NEW_YORK,9,30)]:
            with self.subTest(symbol=symbol), patch.object(session,'forecast') as recalculate:
                series = {symbol:SimpleNamespace(days=[date(2026,12,28)])}
                saved = dict(date='2026-12-28',targetDate='2026-12-29',rates=[55,45,0])
                opening = datetime(2026,12,29,hour,minute,tzinfo=zone)
                def publish(now, prior=saved):
                    return session.publication(symbol,series,now,{},None,prior)
                self.assertIs(publish(opening-timedelta(seconds=1)),recalculate.return_value)
                self.assertIs(publish(opening),saved)
                self.assertIs(publish(opening+timedelta(hours=2)),saved)
                self.assertIsNone(publish(opening,None))
                self.assertIsNone(publish(opening,dict(saved,targetDate='2026-12-30')))
                recalculate.assert_called_once()
                series[symbol].days.append(date(2026,12,29))
                self.assertIs(publish(opening.replace(hour=17)),recalculate.return_value)

    def test_year_end_wait_for_all_us_closes_and_exclude_target_date(self):
        last, target = date(2026,12,30), date(2027,1,4)
        now = datetime(2027,1,4,8,tzinfo=prices.SEOUL)
        series = {s:SimpleNamespace(days=[last]) for s in session.PEERS['kr']}
        self.assertEqual(session.forecast_window('kr',last,series,now),(target,{}))
        for item in series.values():
            item.days.extend([date(2026,12,31),target])
        self.assertEqual(session.forecast_window('kr',last,series,now),
                         (target,{s:'2026-12-31' for s in series}))
        series['sox'].days.pop(0)
        self.assertEqual(session.forecast_window('kr',last,series,now),(target,{}))

    def test_christmas_weekend_wait_for_hong_kong_and_include_japan(self):
        last, target = date(2026,12,24), date(2026,12,28)
        now = datetime(2026,12,28,18,tzinfo=prices.SEOUL)
        series = {s:SimpleNamespace(days=[target]) for s in session.PEERS['us']}
        self.assertEqual(session.forecast_window('us',last,series,now),(target,{}))
        series['n225'].days.insert(0,date(2026,12,25))
        self.assertEqual(session.forecast_window('us',last,series,now-timedelta(hours=1)),(target,{}))
        self.assertEqual(session.forecast_window('us',last,series,now),
                         (target,{s:'2026-12-28' for s in series}))
        series['hsi'].days.clear()
        self.assertEqual(session.forecast_window('us',last,series,now),(target,{}))
