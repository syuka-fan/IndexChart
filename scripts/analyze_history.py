"""Walk-forward audit of the stored market histories. Run from the repository root."""

from bisect import bisect_right
from collections import defaultdict, deque
from datetime import date
from math import erfc, sqrt
from statistics import fmean, median

if __package__:
    from .build_chart import DATA, MARKETS, ROOT, channel_conditions, load_bars, sma_conditions
    from .indicators import daily_channels, moving_averages
    from .probabilities import (EVENTS, PRIOR, WEIGHTS, Frequency, combine, daily_conditions,
                                load_elections)
else:
    from build_chart import DATA, MARKETS, ROOT, channel_conditions, load_bars, sma_conditions
    from indicators import daily_channels, moving_averages
    from probabilities import (EVENTS, PRIOR, WEIGHTS, Frequency, combine, daily_conditions,
                               load_elections)

WARMUP = 1260
TEST = date(2017, 1, 1)
NAMES = {'kospi': '코스피', 'kosdaq': '코스닥', 'sp500': 'S&P 500', 'ixic': '나스닥 종합'}
METHODS = {
    'current': '현재 종합', 'sma': '이동평균', 'channel': '채널·종가 위치', 'price': '전일 등락·연속',
    'volume': '거래량 증감', 'period': '직전 주·월', 'season': '요일·월·분기',
    'election': '선거·미국 주기', 'event': '선거 후 구간만', 'sign': '전일 방향만',
    'recent': '전일 방향 · 최근 5년', 'r1': '1일 수익률 구간', 'r5': '5일 수익률 구간',
    'r20': '20일 수익률 구간', 'ibs': '일중 종가 위치', 'gap': '시가 갭 방향',
    'body': '장중 등락', 'rsi': 'RSI(14)', 'shock': '거래량 배율',
    'vol': '최근 20일 변동폭', 'risk': '1% 변동 예측 · 최근 20일 변동폭',
    'risk1': '1% 변동 예측 · 오늘 1% 변동 여부',
}
RISK = ('risk', 'risk1')


def bin_key(name, value, cuts):
    return name + str(bisect_right(cuts, value))


def extra_signals(bars, i, changes):
    bar = bars[i]
    close = bar.close
    if not i:
        return {}
    side = 'sign'+str((changes[-1] > 0) - (changes[-1] < 0))
    result = {'sign': side, 'recent': side, 'risk1': 'big'+str(abs(changes[-1]) >= 1)}
    for lag in (1, 5, 20):
        if i >= lag:
            change = 100*(close-bars[i-lag].close)/bars[i-lag].close
            result[f'r{lag}'] = bin_key(f'ret{lag}:', change/sqrt(lag), [-2, -1, 0, 1, 2])
    if bar.high is not None and bar.low is not None and bar.high > bar.low:
        result['ibs'] = bin_key('ibs', (close-bar.low)/(bar.high-bar.low), [.2, .4, .6, .8])
    if bar.open is not None:
        result['gap'] = bin_key('gap', bar.open-bars[i-1].close, [0])
        result['body'] = bin_key('body', close-bar.open, [0])
    if i >= 14:
        diffs = [bars[j].close-bars[j-1].close for j in range(i-13, i+1)]
        total = sum(map(abs, diffs))
        if total:
            result['rsi'] = bin_key('rsi', sum(max(0, x) for x in diffs)/total, [.3, .5, .7])
    if i >= 20:
        volumes = [b.volume for b in bars[i-20:i]]
        if bar.volume is not None and all(volumes):
            result['shock'] = bin_key('volratio', bar.volume/fmean(volumes), [.7, 1, 1.5])
        result['vol'] = bin_key('range', fmean(map(abs, changes[-20:])), [.5, .75, 1, 1.5, 2])
        result['risk'] = result['vol']
    return result


def rate(sample):
    values = (sample.up, sample.down, sample.flat)
    n = sum(values)
    return [x/n for x in values]


def estimate(samples, base):
    active = [s for s in samples if s.up+s.down+s.flat]
    if not active:
        return base
    weights = [0., 0., 0.]
    for sample in active:
        n = sample.up + sample.down + sample.flat
        for j, x in enumerate((sample.up, sample.down, sample.flat)):
            weights[j] += (x+PRIOR*base[j])/(n+PRIOR)/len(active)
    return weights


def brier(p, outcome):
    return sum((value-(j == outcome))**2 for j, value in enumerate(p))/2


def walk(bars, market, calendar):
    """Before reading the next close, all model inputs are fixed at bar i."""
    counts, rolling = defaultdict(Frequency), defaultdict(Frequency)
    queue = deque()
    changes = []
    groups_by_day = daily_conditions(bars, market, calendar)
    stream = zip(moving_averages(bars), daily_channels(bars), groups_by_day)
    for i, (sma, lines, groups) in enumerate(stream):
        if i == len(bars)-1:
            break
        bar = bars[i]
        groups = dict(sma=list(sma_conditions(bar.close, sma)),
                      channel=list(channel_conditions(bar.close, *lines, i)), **groups)
        extra = extra_signals(bars, i, changes)
        if i >= WARMUP:
            base, big = rate(counts['all']), rate(counts['riskBase'])
            probs = {'current': [p/100 for p in combine(counts, groups)['rates']]}
            for omitted in WEIGHTS:
                reduced = {key: signals for key, signals in groups.items() if key != omitted}
                probs['omit_'+omitted] = [p/100 for p in combine(counts, reduced)['rates']]
            for key, keys in groups.items():
                probs[key] = estimate([counts[k] for k in keys], base)
            events = [k for k in groups['election'] if '20거래일' in k]
            probs['event'] = estimate([counts[k] for k in events], base)
            for key in METHODS:
                if key in probs:
                    continue
                if key == 'recent':
                    probs[key] = estimate([rolling[extra[key]]], base)
                elif key in RISK:
                    probs[key] = estimate([counts['risk:'+extra[key]]], big)
                else:
                    probs[key] = estimate([counts[extra[key]]], base) if key in extra else base

        change = bars[i+1].close-bar.close
        pct = 100*change/bar.close
        changes.append(pct)
        large = abs(pct) >= 1
        if i >= WARMUP:
            outcome = 0 if change > 0 else 1 if change < 0 else 2
            y = int(not large)
            baseline, riskbase = brier(base, outcome), brier(big, y)
            gains = {key: (riskbase-brier(p, y) if key in RISK else baseline-brier(p, outcome))
                     for key, p in probs.items()}
            for omitted in WEIGHTS:
                gains['omit_'+omitted] -= gains['current']
            yield bars[i+1].day, baseline, riskbase, gains, extra['vol'], large

        keys = {'all', *(k for signals in groups.values() for k in signals)}
        keys.update(value for key, value in extra.items() if key not in RISK)
        for key in keys:
            counts[key].add(change)
        for key in ['riskBase'] + ['risk:'+extra[k] for k in RISK if k in extra]:
            counts[key].add(1 if large else -1)
        if i:
            sign = extra['sign']
            rolling[sign].add(change)
            queue.append((sign, change))
            if len(queue) > WARMUP:
                old, delta = queue.popleft()
                sample = rolling[old]
                sample.up -= delta > 0
                sample.down -= delta < 0
                sample.flat -= delta == 0


def paired_test(differences, lag=20):
    """Normal approximation for the mean paired gain, Bartlett HAC variance."""
    n = len(differences)
    avg = fmean(differences)
    centered = [x-avg for x in differences]
    variance = sum(x*x for x in centered)
    for k in range(1, min(lag+1, n)):
        covariance = sum(a*b for a, b in zip(centered[k:], centered))
        variance += 2*(1-k/(lag+1))*covariance
    se = sqrt(max(0, variance))/n
    return avg, se, erfc(abs(avg)/(sqrt(2)*se)) if se else 1.


def holm(pvalues):
    adjusted = {}
    maximum = 0
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        maximum = max(maximum, (len(pvalues)-i)*pvalues[key])
        adjusted[key] = min(1., maximum)
    return adjusted


def election_returns(bars, events):
    days = [bar.day for bar in bars]
    for event in events:
        d = bisect_right(days, event)
        if d and d+19 < len(days):
            ref = bars[d-1].close
            yield event, [100*(bars[d+h-1].close-ref)/ref for h in (1, 5, 20)]


def add_controls(rows):
    """Extra rolling benchmarks, scored only after the initial validation period."""
    tail = []
    for day, _, riskbase, gains, _, large, *_ in rows:
        if day >= TEST:
            for window in (20, 60):
                rate = fmean(tail[-window:])
                gains[f'vs{window}'] = gains['risk'] - riskbase + (rate-large)**2
        tail.append(large)


def study():
    results, elections, periods = {}, {}, {}
    for market, names in MARKETS.items():
        calendar = load_elections(DATA, market)
        for symbol in names:
            bars = load_bars(DATA / f'{symbol}.csv')
            periods[symbol] = (bars[0].day, bars[-1].day, len(bars))
            elections[symbol] = {EVENTS[market][kind]: list(election_returns(bars, events))
                                 for kind, events in calendar.items()}
            results[symbol] = list(walk(bars, market, calendar))
            print(symbol, periods[symbol], flush=True)
    return results, elections, periods


def report(results, elections, periods):
    lines = []
    def put(*items):
        lines.extend(items)

    def table(columns, values):
        put('', '| ' + ' | '.join(columns) + ' |',
            '| --- |' + ' ---: |'*(len(columns)-1))
        for row in values:
            put('| ' + ' | '.join(map(str, row)) + ' |')
        put('')

    early, late, tests = {}, {}, {}
    controls = {'vs20': '변동폭 모형 vs 최근 20일 발생률', 'vs60': '변동폭 모형 vs 최근 60일 발생률'}
    omissions = {'omit_'+k: METHODS[k]+' 제외' for k in WEIGHTS}
    methods = {**METHODS, **controls, **omissions}
    for name, rows in results.items():
        add_controls(rows)
        early[name] = [r for r in rows if r[0] < TEST]
        late[name] = [r for r in rows if r[0] >= TEST]
        for method in methods:
            tests[name, method] = paired_test([r[3][method] for r in late[name]])
    adjusted = holm({k: v[2] for k, v in tests.items()})
    def sig(name, key):
        return tests[name, key][0] > 0 and adjusted[name, key] < .05
    def gain(rows, key):
        return fmean(r[3][key] for r in rows)
    def base(rows, key):
        return fmean(r[2 if key in RISK else 1] for r in rows)
    def skill(rows, key):
        return f'{100*gain(rows,key)/base(rows,key):+.2f}%'
    def ptext(value):
        return '<0.0001' if value < .0001 else f'{value:.4f}'
    def interval(name, key):
        avg, se, _ = tests[name, key]
        return f'{1000*(avg-1.96*se):+.3f} ~ {1000*(avg+1.96*se):+.3f}'
    def winners(keys):
        matches = []
        for key in keys:
            names = [NAMES[s] for s in results if sig(s,key)]
            if names:
                matches.append(methods[key]+' ('+', '.join(names)+')')
        return ', '.join(matches) or '없음'

    direction = [k for k in METHODS if k not in RISK]
    put('# 네 지수의 다음 거래일 확률 검증', '',
        f'저장된 일봉 {sum(x[2] for x in periods.values()):,}개로 과거 각 마감 시점의 예측을 재현했다. '
        f'초기 학습 후 {sum(map(len, results.values())):,}건을 순차 평가했고 그중 {sum(map(len,late.values())):,}건이 2017년 이후다.',
        '', '## 핵심 결과', '',
        f'- **종가 방향**에서 전체 기간 누적 빈도보다 유의하게 나은 조합은 {winners(direction)}.',
        f'- **다음 날 절대등락률 1% 이상**을 예측할 때 누적 발생률보다 유의하게 나은 조합은 {winners(RISK)}.',
        f'- 최근 20일과 60일의 단순 발생률을 모두 유의하게 앞선 변동폭 모형은 {", ".join(NAMES[s] for s in results if all(sig(s,k) for k in controls)) or "없음"}.',
        f'- 현재 종합에서 한 그룹을 뺐을 때 유의한 개선을 보인 경우는 {winners(omissions)}.',
        '- 위 판정은 2017년 이후 구간과 다중검정 보정 기준이다. 유의하지 않다는 결과는 효과가 정확히 0이라는 뜻으로 해석할 수 없다.',
        '', '## 평가 범위')
    table(['지수', '시세 시작', '마지막 종가', '일봉 수', '평가 첫날', '2016년까지 평가', '2017년 이후 평가'],
          [(NAMES[s], *periods[s], rows[0][0], len(early[s]), len(late[s])) for s, rows in results.items()])
    put('각 지수의 처음 1,260개 등락 결과는 학습용이다. 이후 매일 해당일 마감까지의 시세로 확률을 먼저 만들고 다음 거래일의 종가를 확인한 뒤 집계를 갱신했다. '
        '평가일은 결과가 확인된 날이다. 2017년 이후에도 직전까지 확인된 결과로 계속 갱신한다. [순차 시계열 검증](https://otexts.com/fpp3/toolbox.html#time-series-cross-validation)을 따랐다.',
        '', '## 종가 방향 예측', '',
        '비교 기준은 지수별 과거 전체 상승·하락·보합 빈도다. 현재 종합은 화면에 쓰는 보정·가중치와 소수 첫째 자리 반올림까지 적용했다. '
        '확률과 실제 결과의 제곱 오차인 [브라이어 점수](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)는 낮을수록 좋다. '
        '세 방향의 제곱 오차 합을 2로 나눴다. **개선율**은 (기준 점수 − 모형 점수) / 기준 점수다. 양수가 개선을 뜻한다.')
    table(['지수','2016년까지 개선율','2017년 이후 기준','현재 종합','개선율','차이 95% 구간 ×1,000','보정 p'],
          [(NAMES[s],skill(early[s],'current'), f'{base(r,"current"):.6f}',
            f'{base(r,"current")-gain(r,"current"):.6f}',skill(r,'current'),interval(s,'current'),
            ptext(adjusted[s,'current'])) for s,r in late.items()])
    put('### 과거에 가장 좋았던 방법을 골랐다면', '',
        '2016년까지의 순차 평가 점수만 보고 지수별로 방향 모형 하나를 골랐다. 같은 방법을 이후에도 사용했을 때의 비교다.')
    chosen = {s: max(direction, key=lambda k: gain(rows,k)) for s,rows in early.items()}
    table(['지수','선택한 방법','2016년까지 개선율','2017~2021','2022년 이후','2017년 이후 전체'],
          [(NAMES[s],methods[k],skill(early[s],k),skill([r for r in late[s] if r[0].year < 2022],k),
            skill([r for r in late[s] if r[0].year >= 2022],k),skill(late[s],k)) for s,k in chosen.items()])
    put('### 2017년 이후 방향 모형별 개선율', '',
        '각 후보는 독립적인 예측 방법이다. 기존 종합에서 특정 항목을 삭제했을 때의 차이를 의미하지 않는다. 별표는 보정 p < 0.05인 개선이다.')
    table(['방법',*NAMES.values()],[(methods[k],*[skill(rows,k)+(' ★' if sig(s,k) else '') for s,rows in late.items()]) for k in direction])
    put('### 현재 종합에서 조건군 하나만 제외하면', '',
        '초기 분석 후 가중치의 기여를 확인하기 위해 그룹을 하나씩 제외하고 나머지 가중치를 다시 정규화했다. '
        '2017년 이후 현재 종합 점수에서 제외 후 점수를 뺀 값에 1,000을 곱했다. **양수면 뺐을 때 개선**이다. 별표는 보정 p < 0.05인 개선이다.')
    table(['제외 항목',*NAMES.values()],[(methods[k],*[f'{tests[s,k][0]*1000:+.3f}'+(' ★' if sig(s,k) else '') for s in late]) for k in omissions])
    put('## 선거 후 결과', '',
        '선거 후 첫 거래일을 D로 두고 직전 종가 대비 D, D+4, D+19의 누적 수익률을 계산했다. '
        '세 기간을 모두 측정할 수 있는 선거만 한 회씩 포함했다. 종합 확률과 별개의 사후 비교이며 한국 휴장일에도 선거 직전 종가를 사용한다. '
        '실제 모형은 선거 전날에 미리 이 조건을 붙이지 않는다.')
    table(['지수','선거','횟수','첫날 상승','5일 후 상승','20일 후 상승','20일 수익률 중앙값','20일 최저 ~ 최고'],
          [(NAMES[s],name,len(rows),*[f'{sum(v[j]>0 for _,v in rows)}/{len(rows)}' for j in range(3)],
            f'{median(v[2] for _,v in rows):+.2f}%',f'{min(v[2] for _,v in rows):+.2f}% ~ {max(v[2] for _,v in rows):+.2f}%')
           for s,groups in elections.items() for name,rows in groups.items() if rows])
    put('같은 시장 두 지수는 선거일이 겹치며 한 선거 직후의 20개 일봉도 서로 연관될 수 있다. '
        '특히 한국은 선거 횟수가 적다. 사후 상승 횟수로 인과관계나 다음 날 예측력을 판단하기 어렵다.',
        '', '## 다음 날 1% 이상 움직일 확률', '',
        '다음 종가의 전일 대비 절대등락률이 1% 이상이면 1, 미만이면 0이다. 오늘까지 최근 20개 절대등락률의 산술평균으로 구간을 나누고 '
        '과거 같은 구간의 다음 날 발생 빈도를 추정했다. 아래는 2017년 이후 실제 관측 결과다. 방향과는 별개다.')
    table(['최근 20일 평균 절대등락률',*NAMES.values()],
          [(label,*[f'{fmean(part):.1%} ({len(part)}건)' if part else '자료 없음'
                    for part in ([r[5] for r in records if r[4]=="range"+str(j)] for records in late.values())])
           for j,label in enumerate(['0.5% 미만','0.5~0.75%','0.75~1%','1~1.5%','1.5~2%','2% 이상'])])
    put('구간은 하한을 포함하고 상한을 제외한다. 다음 표의 개선율 기준은 그날까지의 모든 1% 이상 변동 발생률이다.')
    table(['지수','2016년까지 개선율','2017~2021','2022년 이후','2017년 이후 개선율','차이 95% 구간 ×1,000','보정 p'],
          [(NAMES[s],skill(early[s],'risk'),skill([r for r in rows if r[0].year<2022],'risk'),
            skill([r for r in rows if r[0].year>=2022],'risk'),skill(rows,'risk'),interval(s,'risk'),
            ptext(adjusted[s,'risk'])) for s,rows in late.items()])
    put('### 최근 발생률과 추가 비교', '',
        '초기 결과를 확인한 뒤 비교 기준을 최근 20일과 60일의 실제 1% 이상 발생 비율로 바꿔 다시 비교했다. '
        '아래는 기준 점수에서 변동폭 모형 점수를 뺀 값이다. 양수일수록 변동폭 모형의 오차가 작다.')
    table(['지수','최근 20일 대비 차이 ×1,000','보정 p','최근 60일 대비 차이 ×1,000','보정 p'],
          [(NAMES[s],*[v for k in controls for v in (f'{tests[s,k][0]*1000:+.3f}',ptext(adjusted[s,k]))]) for s in late])
    put('## 통계 판정과 한계', '',
        f'- 각 거래일에 두 방법의 점수 차이를 짝지었다. 차이의 평균에 [Newey–West 표준오차](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html)를 적용했다. '
        'Bartlett 가중치, 시차 20일, 양측 정규 근사다. 95% 구간은 비교별 구간이다.',
        f'- 2017년 이후 총 {len(tests)}개 비교에 [Holm 보정](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)을 적용했다. '
        '작은 선거 표본, 시장 구조 변화와 데이터 정정 이력은 이 보정으로 해결되지 않는다. 초기 구간과 5년 단위 수치는 설명용이다.',
        '- 기존 지표군은 현재 방식과 같이 조건별 발생 빈도에 시장 평균 100건을 더해 보정하고 그룹 안에서 평균했다. 조건 자료가 없으면 누적 시장 평균을 사용했다. '
        '최근 5년 방향 모형은 최근 1,260개 거래일 쌍 안에서 같은 방향만 골랐다. 1% 변동 모형의 보정 기준은 누적 1% 변동 발생률이다.',
        '- 수익률 구간은 1·5·20일 등락률(%)을 기간의 제곱근으로 나눈 값의 경계 −2, −1, 0, 1, 2를 사용했다. '
        '일중 종가 위치는 고저 범위의 5등분, 갭과 장중 등락은 음수와 0 이상으로 구분했다. RSI는 최근 14일 상승폭 합을 절대 변화폭 합으로 나눠 30·50·70%로 구분했다. '
        '거래량 배율은 직전 20일 평균 대비 0.7·1·1.5배를 경계로 삼았다.',
        '- 현재 저장본을 사용한 과거 재현이다. 분석자가 이미 볼 수 있는 과거 구간이므로 독립적인 미래 검증은 여전히 필요하다. '
        '예측 오차만 비교했으며 거래비용이나 매매 수익을 검증하지 않았다.',
        '', '## 전체 검정 내역', '',
        '차이와 구간은 브라이어 점수 차이에 1,000을 곱한 값이다. 방향과 변동 여부는 서로 다른 예측 과제다.')
    for s in results:
        put('### '+NAMES[s])
        table(['방법','차이','95% 구간','원 p','보정 p'],
              [(methods[k],f'{tests[s,k][0]*1000:+.3f}',interval(s,k),ptext(tests[s,k][2]),ptext(adjusted[s,k])) for k in methods])
    put('저장소 루트에서 `python3 -B -m scripts.analyze_history`를 실행하면 네 CSV와 두 선거 JSON을 읽어 이 문서를 다시 만든다.')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    (ROOT/'ANALYSIS.md').write_text(report(*study()), encoding='utf-8')
