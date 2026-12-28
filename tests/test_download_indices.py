import json
import unittest
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import download_indices as prices


class DownloadTests(unittest.TestCase):
    def test_closed_sessions(self):
        for month, hour in ((1, 6), (7, 5)):
            now = datetime(2026, month, 8, hour, tzinfo=prices.SEOUL)
            self.assertEqual(prices.cutoff("us", now), date(2026, month, 7))
            self.assertEqual(prices.cutoff("us", now.replace(hour=hour - 1)),
                             date(2026, month, 6))
            self.assertEqual(prices.cutoff("us", now.replace(hour=23)),
                             date(2026, month, 7))
            self.assertEqual(prices.cutoff("kr", now.replace(hour=15)),
                             date(2026, month, 7))
            self.assertEqual(prices.cutoff("kr", now.replace(hour=16)),
                             date(2026, month, 8))

    def test_start_dates_and_first_row(self):
        for name, stamp in [("kospi", "1990-01-04"), ("kosdaq", "1997-01-03"),
                            ("sp500", "1962-01-02"), ("ixic", "1984-10-11")]:
            first = date.fromisoformat(stamp)
            self.assertEqual(prices.FIRST[name], first)
            with self.assertRaises(ValueError):
                prices.format_row(name, first, [1, 2, 1, 2, None])
            loader = "korean_prices" if name in prices.MARKETS["kr"] else "us_prices"
            with patch.object(prices, loader, return_value=[(first, [1, 2, 1, 2, 10])]) as source:
                for full in (False, True):
                    prices.update(name, {}, first, full)
                    source.assert_called_with(name, first, first)

    def test_yahoo_filters_today_and_converts_missing_volume(self):
        stamps = [int(datetime(2026, 12, day, 9, 30, tzinfo=prices.NEW_YORK).timestamp())
                  for day in (24, 28)]
        chart = {"meta": {"symbol": "^IXIC"}, "timestamp": stamps, "indicators": {
            "quote": [{"open": [10, 12], "high": [13, 15], "low": [9, 11],
                       "close": [12, 13], "volume": [0, 20]}]}}
        with patch.object(prices, "fetch", return_value=json.dumps({"chart": {"result": [chart]}})):
            rows = list(prices.us_prices("ixic", date(2026, 12, 1), date(2026, 12, 27)))
        self.assertEqual(rows, [(date(2026, 12, 24), [10, 13, 9, 12, None])])

    def test_incremental_corrections_gaps_and_repeat(self):
        last = date(2026, 12, 24)
        old = {last: ["10.00", "12.00", "9.00", "11.00", "120"]}
        source = [(date(2026, 12, 14), [9, 11, 8, 10, 80]),
                  (last, [10, 12, 9, 12, None])]
        with patch.object(prices, "us_prices", return_value=source) as get:
            end = date(2026, 12, 27)
            new = prices.update("ixic", old, end, False)
            get.assert_called_with("ixic", date(2026, 12, 14), end)
            self.assertEqual(new[last][-2:], ["12.00", "120"])
            self.assertEqual(len(new), 2)
            self.assertEqual(new, prices.update("ixic", new, end, False))
            get.return_value = source[:1]
            with self.assertRaises(ValueError):
                prices.update("ixic", old, end, False)

    def test_fourteen_calendar_days_across_year_boundary(self):
        end = date(2027, 1, 4)
        saved = ["10.00", "12.00", "9.00", "11.00", "120"]
        before = date(2026, 12, 21)
        old = {before: saved, end: saved}
        with patch.object(prices, "korean_prices", return_value=[
                (end, [10, 12, 9, 11, 120])]) as get:
            self.assertEqual(prices.update("kospi", old, end, False), old)
            get.assert_called_once_with("kospi", date(2026, 12, 22), end)

    def test_long_pause_includes_every_unsaved_day(self):
        end = date(2026, 12, 28)
        old = {date(2026, 12, 1): ["10.00", "12.00", "9.00", "11.00", "120"]}
        first_missing = date(2026, 12, 2)
        source = [(first_missing, [10, 12, 9, 11, 120]), (end, [11, 13, 10, 12, 130])]
        with patch.object(prices, "korean_prices", return_value=source) as get:
            new = prices.update("kospi", old, end, False)
            get.assert_called_once_with("kospi", first_missing, end)
            self.assertIn(first_missing, new)

    def test_failure_preserves_both_files(self):
        original = "date,open,high,low,close,volume\n2026-12-24,10.00,12.00,9.00,11.00,120\n"
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{name}.csv" for name in prices.MARKETS["kr"]]
            for path in paths:
                path.write_text(original)
            day = date(2026, 12, 24)
            responses = [[(day, [10, 12, 9, 12, 121])], [(day, [10, 12, 9, 16, 122])]]
            with patch.object(prices, "korean_prices", side_effect=responses):
                with self.assertRaisesRegex(ValueError, "invalid price range"):
                    prices.run("kr", Path(folder), False,
                               datetime(2026, 12, 28, 16, 10, tzinfo=prices.SEOUL))
            for path in paths:
                self.assertEqual(path.read_text(), original)
