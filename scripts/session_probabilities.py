"""Forecast a single next-session close at local close and again before open."""

import argparse
import json
from bisect import bisect_left
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.build_chart import DATA, MARKETS, load_bars, session_signature
from scripts.probabilities import percentages
from scripts.rank_inputs import cutoff
from scripts.research_auroc import closing_vector, pair_rank
from scripts.research_direction import TEST, auc, load_elections, logistic, observations, returns
from scripts.research_sessions import PRE, Series, predict, session_features

# Frozen by the 2017-2021 selection, never picked from the evaluation period.
MODELS = {'kospi':'foreign', 'kosdaq':'blend', 'sp500':'two_stage', 'ixic':'blend'}
PEERS = {'kr': ('sp500','ixic','ewy','sox'), 'us': ('kospi','kosdaq','n225','hsi')}
EXCHANGES = {'kr':'XKRX', 'us':'XNYS', 'jp':'XTKS', 'hk':'XHKG'}
EVALUATE = date(2022,1,1)
CLOSE_MODELS = {'kospi':('순위 회귀 3년',756), 'kosdaq':('순위 회귀 10년',2520),
                'sp500':('순위 회귀 10년',2520), 'ixic':('해외 지표 포함 순위 회귀',2520)}


def calibrate(scores, labels, first):
    """Fit the score-to-frequency mapping on previously resolved forecasts only."""
    output = []
    for t in range(first,len(scores),63):
        begin = max(0,t-1260)
        sample = labels[begin:t]
        nonflat = sample != 2
        flat = 1-nonflat.mean()
        up = logistic(scores[begin:t][nonflat,None], (sample[nonflat]==0).astype(float),
                      scores[t:t+63,None], penalty=.01)
        output.extend([(float(p*(1-flat)),float((1-p)*(1-flat)),float(flat)) for p in up])
    return np.array(output)


def review(probs, labels, first):
    actual = np.eye(3)[labels]
    past = np.cumsum(actual,axis=0)
    baseline = past[first-1:-1]/np.arange(first,len(labels))[:,None]
    observed = actual[first:]
    def loss(p):
        return float(np.mean(np.sum((p-observed)**2,axis=1))/2)
    return dict(n=len(observed), brier=round(loss(probs),6),
                baseline=round(loss(baseline),6), auc=round(float(auc(labels[first:],probs[:,0])),4),
                predicted=round(float(probs[:,0].mean())*100,2),
                observed=round(float(observed[:,0].mean())*100,2))


def overseas_end(region, latest, now):
    # The historical KR window excludes its target day, the US window includes it.
    if region == 'kr':
        if len(set(latest)) != 1 or max(latest)>cutoff('us',now):
            return None
        return latest[0]+timedelta(days=1)
    end = max((d for d in latest if d is not None),default=None)
    if latest[0]!=latest[1] or end is None or end>min(cutoff(m,now) for m in ('kr','jp','hk')):
        return None
    return end


@lru_cache(maxsize=16)
def exchange(market, last):
    import exchange_calendars
    return exchange_calendars.get_calendar(EXCHANGES[market], start=last-timedelta(days=30),
                                           end=last+timedelta(days=30))


def forecast_window(region, last, series, now):
    """Use only complete overseas sessions between the local close and next open."""
    target = exchange(region,last).next_session(last).date()
    # New York dates precede Seoul's open. Asian dates include the US target day.
    offset = timedelta(days=int(region == 'us'))
    begin, stop = last+offset, target+offset
    latest = {}
    for name in PEERS[region]:
        market = 'us' if region == 'kr' else {'n225':'jp','hsi':'hk'}.get(name,'kr')
        expected = exchange(market,last).sessions_in_range(begin,stop-timedelta(days=1))
        days = series[name].days
        actual = days[bisect_left(days,begin):bisect_left(days,stop)]
        if actual != list(expected.date):
            return target, {}
        if actual:
            latest[name] = actual[-1]
    if not latest:
        return target, {}
    # A market closed throughout the window contributes zero and has no new input.
    stamps = [latest.get(name) for name in PEERS[region]]
    if overseas_end(region,stamps,now) is None:
        return target, {}
    return target, {name:d.isoformat() for name,d in latest.items()}


def closing_scores(symbol, series, data, calendar, start, labels):
    """Replay the selected local-close ranker, including one as-yet unlabelled row."""
    region = 'kr' if symbol in MARKETS['kr'] else 'us'
    history = {s:(series[s].days,returns(bars)) for s,bars in data.items()}
    records = observations(data[symbol],region,calendar,symbol,history,include_pending=True)
    days = series[symbol].days
    vectors = []
    for i, record in enumerate(records, start=200):
        if i < start-1:
            continue
        cross = record[-1]
        if symbol == 'ixic':
            lag, _, _ = session_features(symbol,series,days[i-1],days[i])
            vector = lag + cross[:5] + cross[11:18]
        else:
            vector = closing_vector(cross,history[symbol][1],i,days[i])
        vectors.append(vector)
    x = np.asarray(vectors)
    length = CLOSE_MODELS[symbol][1]
    return np.concatenate([pair_rank(x[t-length:t],labels[t-length:t],x[t:t+63])
                           for t in range(2520,len(x),63)])


def forecast(symbol, series, now, data, directory):
    region = 'kr' if symbol in MARKETS['kr'] else 'us'
    own = series[symbol]
    last = own.days[-1]
    if last > cutoff(region,now):
        raise ValueError(f'{symbol}: local session has not closed yet')
    target, inputs = forecast_window(region,last,series,now)
    start = int(np.searchsorted(own.days,TEST))-2520
    if start<201:
        raise ValueError(f'{symbol}: insufficient pre-2017 history')
    dates = own.days[start:]+[target]
    changes = np.diff(own.close[start-1:])
    labels = np.where(changes>0,0,np.where(changes<0,1,2))
    first = int(np.searchsorted(dates[2520:],EVALUATE))

    def summarize(model, scores):
        resolved = labels[2520:]
        probs = calibrate(scores,resolved,first)
        if len(probs) != len(resolved)-first+1:
            raise ValueError(f'{symbol}: missing pending prediction')
        return dict(model=model, rates=percentages(probs[-1]),
                    review=review(probs[:-1],resolved,first))

    close = summarize(CLOSE_MODELS[symbol][0],closing_scores(
        symbol,series,data,load_elections(directory,region),start,labels))
    common = dict(date=last.isoformat(),targetDate=target.isoformat(),inputs=inputs)
    if not inputs:
        return dict(**common,stage='close',**close)
    features = [session_features(symbol,series,own.days[i-2],own.days[i-1],day)
                for i,day in enumerate(dates,start)]
    _, full, compact = map(np.asarray,zip(*features))
    method = MODELS[symbol]
    scores = predict((np.array(dates),labels),
                     (None,None,full,compact,None,own.gap[start:],own.body[start:]),method)
    return dict(**common,stage='overseas',atClose=close,**summarize(PRE[method],scores))


def publication(symbol, series, now, data, directory, previous):
    """Freeze the published outlook at the target open until a new close arrives."""
    region = 'kr' if symbol in MARKETS['kr'] else 'us'
    last = series[symbol].days[-1]
    calendar = exchange(region,last)
    target = calendar.next_session(last)
    if now < calendar.session_open(target):
        return forecast(symbol,series,now,data,directory)
    # Late feeds and corrections must not rewrite an already-open session's outlook.
    if (previous and previous.get('date') == last.isoformat()
            and previous.get('targetDate') == target.date().isoformat()):
        return previous
    return None


def refresh(directory, now):
    series, data = {}, {}
    for name in MODELS:
        bars = load_bars(directory/f'{name}.csv')
        data[name] = bars
        series[name] = Series([b.day for b in bars],[b.open for b in bars],[b.close for b in bars])
    for name in ('n225','hsi','ewy','sox'):
        series[name] = Series.load(name,directory)
    target = directory/'session_probabilities.json'
    previous = json.loads(target.read_text(encoding='utf-8'))['indices'] if target.exists() else {}
    values = {}
    for s in MODELS:
        v = publication(s,series,now,data,directory,previous.get(s))
        if v is None:
            print(s,'no saved forecast before open, awaiting next close',flush=True)
            continue
        values[s] = v
        print(s,v['date'],'->',v['targetDate'],v['stage'],v['rates'],v['review'],flush=True)
    result = dict(signature=session_signature(directory),indices=values)
    with TemporaryDirectory(dir=directory) as tmp:
        pending = Path(tmp)/target.name
        pending.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
        pending.replace(target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=DATA)
    refresh(parser.parse_args().data_dir, datetime.now().astimezone())
