"""Build a standalone index.html or refresh the synthetic template preview."""

import argparse
import json
from hashlib import sha256
from datetime import date, timedelta
from math import isclose, sin, pi
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

if __package__:
    from .download_indices import DATA, MARKETS, read_csv
    from .indicators import Bar, WINDOW, daily_channels, moving_averages
    from .probabilities import (PRIOR, Frequency, combine, daily_conditions, load_elections)
else:
    from download_indices import DATA, MARKETS, read_csv
    from indicators import Bar, WINDOW, daily_channels, moving_averages
    from probabilities import (PRIOR, Frequency, combine, daily_conditions, load_elections)

ROOT = DATA.parent
TEMPLATE = ROOT / 'template.html'
PREVIEW = '<script src="demo-data.js"></script>'


def load_bars(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError(f'No prices in {path}')
    return [Bar(day, *(float(x) if x else None for x in fields[:4]),
                int(fields[4]) if fields[4] else None)
            for day, fields in sorted(rows.items())]


def demo_bars(index):
    rng = Random(31 + index)
    scale = [32, 8.7, 61, 192][index]
    drift = [0.053, -0.035, 0.023, 0.07][index]
    day = date(2026, 12, 28)
    dates = []
    while len(dates) < 550:
        if day.weekday() < 5:
            dates.append(day)
        day -= timedelta(days=1)
    bars = []
    for t in range(-549, 1):
        wave = sin(2*pi*(t - 1 + [0, 13, 16, 24][index])/34)
        center = 100 + t*drift + 4*wave + 0.65*sin(t*0.71) + rng.uniform(-0.65, 0.65)
        o = center + rng.uniform(-1, 1)
        close = center + rng.uniform(-0.9, 0.9)
        prices = [o, max(o, close) + rng.uniform(.2, 1.1),
                  min(o, close) - rng.uniform(.2, 1.1), close]
        bars.append(Bar(dates.pop(), *(round(x*scale, 2) for x in prices), rng.randint(95, 490)*10**6))
    return bars


def line_data(line, bars, i):
    if line is None:
        return None
    def point(t):
        return [bars[t].day.isoformat(), round(line.at(t), 6), t - i]
    return [point(line.a), point(line.b), point(i)]


def conditions(close, sma, resistance, support, trend, i):
    yield 'all'
    yield from sma_conditions(close, sma)
    yield from channel_conditions(close, resistance, support, trend, i)


def sma_conditions(close, sma):
    for period, average in sma.items():
        if average is None:
            continue
        if isclose(close, average, rel_tol=1e-14):
            relation = 'equal'
        else:
            relation = 'above' if close > average else 'below'
        yield f'{relation}{period}'


def channel_conditions(close, resistance, support, trend, i):
    if resistance is None or support is None:
        return
    if trend:
        yield trend
    low, high = support.at(i), resistance.at(i)
    if high <= low:
        return
    position = (close - low) / (high - low)
    if position < 0:
        yield 'underSupport'
    elif position > 1:
        yield 'overResistance'
    elif position < 1/3:
        yield 'lower'
    elif position < 2/3:
        yield 'middle'
    else:
        yield 'upper'


def position_guide(close, resistance, support, i):
    if resistance is None or support is None:
        return None
    low, high = support.at(i), resistance.at(i)
    width = high - low
    if width <= 0:
        return None
    return dict(ticks=[round(low + width*k/3, 5) for k in range(4)],
                percent=round(100*(close-low)/width, 1),
                distance=round(max(low-close, close-high, 0), 5))


def snapshot(bars, market='kr', calendar=None):
    calendar = calendar or {}
    start = max(0, len(bars) - WINDOW)
    signals = daily_conditions(bars, market, calendar)
    averages = moving_averages(bars)
    counts = {}
    technical_keys = {}
    rows = []
    previous = []
    for i, (bar, sma, lines) in enumerate(zip(bars, averages, daily_channels(bars))):
        resistance, support, trend = lines
        change = bar.close - bars[i-1].close if i else None
        # Today's close resolves yesterday's conditions only.
        for key in previous:
            counts[key].add(change)
        groups = {'sma': list(sma_conditions(bar.close, sma)),
                  'channel': list(channel_conditions(bar.close, resistance, support, trend, i))}
        technical = ['all'] + groups['sma'] + groups['channel']
        technical_keys.update(dict.fromkeys(technical))
        groups.update(next(signals))
        previous = ['all'] + [key for keys in groups.values() for key in keys]
        for key in previous:
            if key not in counts:
                counts[key] = Frequency()
        if i < start:
            continue
        probability = combine(counts, groups)
        rows.append(dict(date=bar.day.isoformat(), o=bar.open, h=bar.high, l=bar.low,
                         c=bar.close, v=bar.volume, change=round(change, 2) if i else None,
                         pct=round(100*change/bars[i-1].close, 2) if i else None,
                         sma={n: round(x, 5) if x is not None else None for n, x in sma.items()},
                         resistance=line_data(resistance, bars, i),
                         support=line_data(support, bars, i), trend=trend,
                         position=position_guide(bar.close, resistance, support, i),
                         matches=technical,
                         stats={key: counts[key].summary() for key in technical_keys},
                         probability=probability))
    return rows


def session_signature(directory):
    digest = sha256()
    for name in ('kospi','kosdaq','sp500','ixic','ewy','sox','n225','hsi'):
        digest.update((directory/f'{name}.csv').read_bytes().replace(b'\r\n',b'\n'))
    for market in MARKETS:
        calendar = directory/f'{market}_elections.json'
        if calendar.exists():
            digest.update(calendar.read_bytes().replace(b'\r\n',b'\n'))
    return digest.hexdigest()


def session_data(directory):
    path = directory/'session_probabilities.json'
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding='utf-8'))
    if saved['signature'] != session_signature(directory):
        print('Overseas estimates omitted: run python3 -m scripts.session_probabilities')
        return {}
    return saved['indices']


def build(directory, demo=False):
    data = {}
    sessions = {} if demo else session_data(directory)
    for market, names in MARKETS.items():
        calendar = load_elections(directory, market)
        for name in names:
            bars = demo_bars(len(data)) if demo else load_bars(directory / f'{name}.csv')
            rows = snapshot(bars, market, calendar)
            # Keep the full estimate, but omit election details from viewer data.
            for row in rows:
                estimate = row['probability']
                estimate['factors'] = [f for f in estimate['factors'] if f['group'] != 'election']
            data[name] = dict(start=bars[0].day.isoformat(), rows=rows)
            if name in sessions and sessions[name]['date'] == rows[-1]['date']:
                data[name]['session'] = sessions[name]
            print(name, rows[-1]['date'], rows[-1]['trend'], flush=True)
    payload = json.dumps(dict(demo=demo, indices=data, prior=PRIOR),
                         ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    script = f'window.chartData={payload};\n'
    if demo:
        return script
    template = TEMPLATE.read_text(encoding='utf-8')
    if template.count(PREVIEW) != 1:
        raise ValueError('Expected one preview script in template.html')
    return template.replace(PREVIEW, f'<script>{script}</script>')


def refresh(directory, demo):
    target = ROOT / ('demo-data.js' if demo else 'index.html')
    output = build(directory, demo)
    with TemporaryDirectory(dir=ROOT) as tmp:
        pending = Path(tmp) / target.name
        pending.write_text(output, encoding='utf-8')
        pending.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--demo', action='store_true', help='Rebuild demo-data.js only')
    mode.add_argument('--both', action='store_true', help='Rebuild index.html and demo-data.js')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    if not args.demo:
        refresh(args.data_dir, False)
    if args.demo or args.both:
        refresh(args.data_dir, True)
