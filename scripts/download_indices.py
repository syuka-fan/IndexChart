"""Download daily index data. Run with Python 3.9+ and an IANA time zone database."""

import argparse
import ast
import csv
import json
import math
import time
from datetime import date, datetime, timedelta
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

if __package__:
    from . import rank_inputs
else:
    import rank_inputs

SEOUL = ZoneInfo("Asia/Seoul")
NEW_YORK = ZoneInfo("America/New_York")
DAY = timedelta(days=1)
REFRESH_DAYS = 14
DATA = Path(__file__).resolve().parents[1] / "data"
HEADER = ["date", "open", "high", "low", "close", "volume"]
MARKETS = {"kr": ("kospi", "kosdaq"), "us": ("sp500", "ixic")}
# Retry only the completed sessions used by the upcoming market's forecast.
PREOPEN = {"pre-kr": ("kr", "us"), "pre-us": ("us", "kr", "jp", "hk")}
# First session with all five OHLCV fields, including verified Naver supplements.
FIRST = {
    "kospi": date(1990, 1, 4), "kosdaq": date(1997, 1, 3),
    "sp500": date(1962, 1, 2), "ixic": date(1984, 10, 11),
}


cutoff = rank_inputs.cutoff


def fetch(url, form=None):
    headers = {}
    if "yahoo.com/" in url or form:
        headers["User-Agent"] = "Mozilla/5.0"
    if form:
        headers["Referer"] = "https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd"
    req = Request(url, urlencode(form).encode() if form else None, headers)
    for attempt in range(3):
        try:
            with urlopen(req, timeout=35) as response:
                return response.read().decode("utf-8-sig")
        except (OSError, IncompleteRead) as error:
            if attempt == 2 or (isinstance(error, HTTPError) and error.code < 500):
                raise
            time.sleep(2 ** attempt)


def krx(name, start, end):
    # KRX accepts at most two years at a time. Space out sequential requests.
    fields = ["OPNPRC_IDX", "HGPRC_IDX", "LWPRC_IDX", "CLSPRC_IDX", "ACC_TRDVOL"]
    while start <= end:
        until = min(end, date(start.year + 1, 12, 31))
        response = fetch("https://data.krx.co.kr/comm/bldAttendant/getJsonData.cmd", {
            "bld": "dbms/MDC/STAT/standard/MDCSTAT00301",
            "indIdx": "1" if name == "kospi" else "2", "indIdx2": "001",
            "strtDd": start.strftime("%Y%m%d"), "endDd": until.strftime("%Y%m%d"),
            "share": 1, "money": 1, "csvxls_isNo": "false",
        })
        rows = json.loads(response)["output"]
        if not rows and until - start > timedelta(days=14):
            raise ValueError(f"{name}: empty KRX response for {start}..{until}")
        for row in rows:
            day = date.fromisoformat(row["TRD_DD"].replace("/", "-"))
            if not start <= day <= until:
                raise ValueError(f"{name}: unexpected KRX date {day}")
            yield day, [None if row[k] == "-" else float(row[k].replace(",", ""))
                        for k in fields]
        start = until + DAY
        time.sleep(1)


def naver_kospi():
    raw = fetch("https://api.finance.naver.com/siseJson.naver?symbol=KOSPI"
                "&requestType=1&startTime=19900104&endTime=19941227&timeframe=day")
    # Naver returns a list with a single-quoted header.
    return {datetime.strptime(row[0], "%Y%m%d").date(): row[1:5]
            for row in ast.literal_eval(raw.strip())[1:]}


def korean_prices(name, start, end):
    extra = naver_kospi() if name == "kospi" and start <= date(1994, 12, 27) else {}
    for day, prices in krx(name, start, end):
        if day in extra and None in prices[:3]:
            other = extra[day]
            if prices[3] != other[3]:
                raise ValueError(f"{day}: KRX/Naver closes disagree")
            if day == date(1992, 1, 13) and other[0] < other[2]:
                other[0] = other[2] = None
            for i in range(3):
                if prices[i] is None:
                    prices[i] = other[i]
        yield day, prices


def sp500_closes(start, end):
    raw = fetch("https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500"
                f"&cosd={start}&coed={end}")
    rows = csv.DictReader(raw.splitlines())
    closes = {date.fromisoformat(r["observation_date"]): float(r["SP500"])
              for r in rows if r["SP500"] not in ("", ".")}
    if not closes:
        raise ValueError("Empty FRED series: SP500")
    return closes


def us_prices(name, start, end):
    symbol = "^GSPC" if name == "sp500" else "^IXIC"
    # Yahoo's upper bound is exclusive. Also filter returned bars by local date.
    def timestamp(day):
        return int(datetime.combine(day, datetime.min.time(), NEW_YORK).timestamp())

    raw = fetch(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}"
                f"?period1={timestamp(start)}&period2={timestamp(end + DAY)}&interval=1d&includePrePost=false")
    chart = json.loads(raw)["chart"]["result"][0]
    if chart["meta"]["symbol"] != symbol:
        raise ValueError(f"Unexpected symbol for {name}")
    bars = chart["indicators"]["quote"][0]
    closes = sp500_closes(start, end) if name == "sp500" else {}
    for i, ts in enumerate(chart["timestamp"]):
        day = datetime.fromtimestamp(ts, NEW_YORK).date()
        if not start <= day <= end:
            continue
        prices = [round(bars[k][i], 2) if bars[k][i] is not None else None
                  for k in HEADER[1:5]]
        prices[3] = closes.get(day, prices[3])
        yield day, prices + [bars["volume"][i] or None]


def format_row(name, day, values):
    o, h, low, close, volume = values
    if o == h == low == close:
        o = h = low = None
    valid_day = day.weekday() < 5 or (name in MARKETS["kr"] and
                day.weekday() == 5 and day <= date(1998, 12, 5))
    if not valid_day or close is None or any(
            x is not None and (x <= 0 or not math.isfinite(x)) for x in (o, h, low, close)):
        raise ValueError(f"{name} {day}: invalid date or prices {values}")
    if ((h is not None and h < max(close, o or close)) or
            (low is not None and low > min(close, o or close))):
        raise ValueError(f"{name} {day}: invalid price range {values}")
    if volume is not None and (volume < 0 or int(volume) != volume):
        raise ValueError(f"{name} {day}: invalid volume {volume}")
    if day == FIRST[name] and None in (o, h, low, volume):
        raise ValueError(f"{name} {day}: missing first-day OHLCV")
    if day >= date(1997, 1, 1) and None in (o, h, low):
        raise ValueError(f"{name} {day}: incomplete prices")
    return [f"{x:.2f}" if x is not None else "" for x in (o, h, low, close)] + [
        str(int(volume)) if volume is not None else ""]


def read_csv(path):
    rows = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader, None) != HEADER:
                raise ValueError(f"{path}: unexpected header")
            for stamp, *fields in reader:
                day = date.fromisoformat(stamp)
                if day in rows or len(fields) != 5 or not fields[3]:
                    raise ValueError(f"{path}: invalid row for {stamp}")
                rows[day] = fields
    return rows


def update(name, current, end, full):
    start = FIRST[name]
    if not full and current:
        # Count the cutoff itself and cover any longer gap since the last run.
        recent = end - timedelta(days=REFRESH_DAYS - 1)
        start = max(start, min(recent, max(current) + DAY))
    print(f"{name}: fetching {start}..{end}", flush=True)
    download = korean_prices if name in MARKETS["kr"] else us_prices
    merged = current.copy()
    seen = set()
    for day, values in download(name, start, end):
        if day in seen or not start <= day <= end:
            raise ValueError(f"{name}: unexpected or duplicate date {day}")
        seen.add(day)
        row = format_row(name, day, values)
        if day in current:
            row = [new or old for new, old in zip(row, current[day])]
        merged[day] = row
    if not seen or max(seen) < end - timedelta(days=14):
        raise ValueError(f"{name}: missing or stale history")
    if (full or not current) and FIRST[name] not in seen:
        raise ValueError(f"{name}: missing first trading date")
    missing = {day for day in current if start <= day <= end} - seen
    if missing:
        raise ValueError(f"{name}: source omitted {len(missing)} saved dates")
    return merged


def run(market, directory, full, now, aux_only=False):
    directory.mkdir(parents=True, exist_ok=True)
    selected = rank_inputs.AUX if market == "all" else PREOPEN.get(market, (market,))
    # Validate every selected index before replacing any file.
    with TemporaryDirectory(dir=directory) as tmp:
        staged = []
        for region, inputs in rank_inputs.AUX.items():
            if region not in selected:
                continue
            end = cutoff(region, now)
            dates = None
            for name in (() if aux_only else MARKETS.get(region, ())):
                path = directory / f"{name}.csv"
                old = read_csv(path)
                if old and max(old) > end:
                    raise ValueError(f"{name}: saved date {max(old)} is past the close cutoff {end}")
                rows = update(name, old, end, full)
                if dates is not None:
                    first = max(min(dates), min(rows))
                    gaps = [d for d in dates ^ rows.keys() if first <= d <= end]
                    if gaps:
                        raise ValueError(f"{region}: trading dates differ at {min(gaps)}")
                dates = rows.keys()
                print(f"{name}: {len(rows)} rows through {max(rows)}, "
                      f"{len(rows)-len(old)} added, {sum(old[d]!=rows[d] for d in old)} corrected")
                if rows != old:
                    pending = Path(tmp) / path.name
                    with pending.open("w", encoding="utf-8", newline="") as stream:
                        writer = csv.writer(stream, lineterminator="\n")
                        writer.writerow(HEADER)
                        writer.writerows([day, *rows[day]] for day in sorted(rows))
                    staged.append((pending, path))
            for name in inputs:
                pair = rank_inputs.stage(name, directory, tmp, end, full, fetch, REFRESH_DAYS)
                if pair:
                    staged.append(pair)
        for pending, path in staged:
            pending.replace(path)


def main(aux_only=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=["all", *rank_inputs.AUX, *PREOPEN], default="all")
    parser.add_argument("--full", action="store_true", help="Refresh the entire history")
    parser.add_argument("--data-dir", type=Path, default=DATA, help="CSV directory")
    args = parser.parse_args()
    run(args.market, args.data_dir, args.full, datetime.now(SEOUL), aux_only)


if __name__ == "__main__":
    main()
