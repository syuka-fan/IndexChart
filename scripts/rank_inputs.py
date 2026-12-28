"""Regular-session open and close inputs shared by the dashboard and research."""

import csv
import json
from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

CACHE = Path(__file__).resolve().parents[1]/'data'
AUX = {'kr': (), 'jp': ('n225',), 'hk': ('hsi',), 'uk': ('cspx','cndx'), 'us': ('ewy','sox')}
# Earliest publication boundary in local time. Scheduled jobs leave an extra buffer.
HOURS = {
    'kr': ('Asia/Seoul', 16, 0), 'jp': ('Asia/Tokyo', 15, 30),
    'hk': ('Asia/Hong_Kong', 16, 10), 'uk': ('Europe/London', 16, 45),
    'us': ('America/New_York', 16, 0),
}
TICKERS = {'ewy':'EWY', 'sox':'^SOX', 'n225':'^N225', 'hsi':'^HSI',
           'cspx':'CSPX.L', 'cndx':'CNDX.L'}
SOURCES = {name:(TICKERS[name], HOURS[market][0]) for market,names in AUX.items() for name in names}
START = date(2010, 1, 1)
HEADER = ['date', 'open', 'close']


def cutoff(market, now):
    zone, hour, minute = HOURS[market]
    local = now.astimezone(ZoneInfo(zone))
    return local.date() - timedelta(days=int((local.hour,local.minute) < (hour,minute)))


def validate(day, op, close):
    if day.weekday() >= 5 or not all(isfinite(p) and p > 0 for p in (op,close)):
        raise ValueError(f'Invalid session on {day}')


def download(name, start, end, fetch):
    ticker, zone = SOURCES[name]
    tz = ZoneInfo(zone)
    def stamp(day):
        return int(datetime.combine(day, datetime.min.time(), tz).timestamp())
    url = (f'https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker)}'
           f'?period1={stamp(start)}&period2={stamp(end+timedelta(days=1))}&interval=1d&includePrePost=false')
    chart = json.loads(fetch(url))['chart']['result'][0]
    meta = chart['meta']
    if meta['symbol'] != ticker or (zone == 'Europe/London' and meta['currency'] != 'USD'):
        raise ValueError(f'Unexpected instrument: {meta["symbol"]}, {meta["currency"]}')
    series = chart['indicators']['quote'][0]
    rows = {}
    supplement = None
    for i, ts in enumerate(chart['timestamp']):
        day = datetime.fromtimestamp(ts, tz).date()
        if not start <= day <= end:
            continue
        op, close = series['open'][i], series['close'][i]
        if op is None and close is None:
            continue
        if name == 'n225' and close is None:
            if supplement is None:
                raw = fetch('https://fred.stlouisfed.org/graph/fredgraph.csv?id=NIKKEI225'
                            f'&cosd={day}&coed={end}')
                supplement = {row['observation_date']:float(row['NIKKEI225'])
                              for row in csv.DictReader(raw.splitlines())
                              if row['NIKKEI225'] not in ('', '.')}
            close = supplement.get(day.isoformat())
        if day in rows or op is None or close is None:
            raise ValueError(f'{ticker}: duplicate or incomplete prices on {day}')
        validate(day,op,close)
        rows[day] = (float(op),float(close))
    if not rows or max(rows) < end-timedelta(days=14):
        raise ValueError(f'{ticker}: missing or stale history')
    if start == START and min(rows).year != START.year:
        raise ValueError(f'{ticker}: incomplete initial history')
    return rows


def stage(name, directory, tmp, end, full, fetch, refresh_days):
    path = directory/f'{name}.csv'
    saved = {}
    if path.exists():
        with path.open(encoding='utf-8',newline='') as stream:
            reader = csv.reader(stream)
            if next(reader, None) != HEADER:
                raise ValueError(f'{path}: unexpected header')
            for stamp, op, close in reader:
                day = date.fromisoformat(stamp)
                if day in saved or day > end:
                    raise ValueError(f'{name}: unexpected date {day}')
                prices = float(op),float(close)
                validate(day,*prices)
                saved[day] = prices
    start = START
    if saved and not full:
        start = max(START,min(end-timedelta(days=refresh_days-1),max(saved)+timedelta(days=1)))
    fresh = download(name,start,end,fetch)
    missing = {d for d in saved if d>=start} - fresh.keys()
    if missing:
        raise ValueError(f'{name}: missing saved date {min(missing)}')
    rows = {**saved,**fresh}
    print(f'{name}: {len(rows)} rows through {max(rows)}', flush=True)
    if rows != saved:
        pending = Path(tmp)/path.name
        with pending.open('w',encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream,lineterminator='\n')
            writer.writerow(HEADER)
            writer.writerows((d,*rows[d]) for d in sorted(rows))
        return pending,path


if __name__ == '__main__':
    if __package__:
        from .download_indices import main
    else:
        from download_indices import main
    main(aux_only=True)
