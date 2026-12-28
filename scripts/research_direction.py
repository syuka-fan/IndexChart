"""Research-only next-close models. Run python3 -m scripts.research_direction with NumPy."""

from bisect import bisect_right
from collections import defaultdict
from datetime import date, timedelta
from math import sqrt

import numpy as np

from scripts.analyze_history import (DATA, MARKETS, NAMES, ROOT, TEST, WARMUP, Frequency,
                                     WEIGHTS, brier, channel_conditions, combine, daily_channels,
                                     daily_conditions, estimate, holm, load_bars, load_elections,
                                     moving_averages, paired_test, rate, sma_conditions)

REFIT = 63
# Freeze each market at its actual final observation for this study.
LAST = {s: date(2026, 12, 28 if s in MARKETS['kr'] else 24) for s in NAMES}
CANDIDATES = {
    'adaptive': '성과 가중 평균',
    'stack': '조건군 확률 회귀',
    'own': '지표 회귀 · 누적',
    'short': '지표 회귀 · 최근 1,260일',
    'cross': '타 지수 포함 · 누적',
    'cross_short': '타 지수 포함 · 최근 1,260일',
    'mix': '후보 균등 평균',
}
MODELS = {**CANDIDATES, 'selected': '2016년까지 선택'}
REFS = {'base': '시장 누적', 'current': '현재 종합'}


def returns(bars):
    return [0.] + [100*(b.close-a.close)/a.close for a, b in zip(bars, bars[1:])]


def foreign_features(series, cutoff):
    """Look up the last available peer return and five-day change."""
    dates, changes = series
    j = bisect_right(dates, cutoff)-1
    if j < 5 or (cutoff-dates[j]).days > 7:
        return [0., 0.]
    return [changes[j], sum(changes[j-4:j+1])/sqrt(5)]


def peers(symbol, day, history):
    features = []
    for other, series in history.items():
        if other == symbol:
            continue
        prior = symbol in MARKETS['kr'] and other in MARKETS['us']
        features += foreign_features(series, day-timedelta(days=int(prior)))
    return features


def price_features(bars, changes, i):
    c = bars[i]
    r = changes[i-19:i+1]
    vol = max(.1, sqrt(sum(x*x for x in r)/20))
    momentum = [sum(changes[i-h+1:i+1])/sqrt(h)/vol for h in (1, 5, 20, 60, 200)]
    gap = 100*(c.open/bars[i-1].close-1)/vol if c.open else 0.
    position = ((c.close-c.low)/(c.high-c.low)-.5
                if c.high is not None and c.low is not None and c.high > c.low else 0.)
    v = [b.volume for b in bars[i-20:i]]
    turnover = c.volume*20/sum(v)-1 if c.volume and all(v) else 0.
    return momentum + [gap, position, turnover, vol, abs(r[-1])/vol, momentum[0]*vol]


def observations(bars, market, calendar, symbol, history, *, include_pending=False):
    """Collect true prequential group forecasts. Update counts only after prediction."""
    changes = returns(bars)
    counts = defaultdict(Frequency)
    advantages = np.zeros(len(WEIGHTS)+1)
    stream = zip(moving_averages(bars), daily_channels(bars), daily_conditions(bars, market, calendar))
    for i, (sma, lines, groups) in enumerate(stream):
        if i == len(bars)-1 and not include_pending:
            break
        bar = bars[i]
        groups = dict(sma=list(sma_conditions(bar.close, sma)),
                      channel=list(channel_conditions(bar.close, *lines, i)), **groups)
        if i >= 200:
            base = rate(counts['all'])
            experts = [base] + [estimate([counts[k] for k in groups.get(group, ())], base) for group in WEIGHTS]
            weights = np.exp(2*(advantages-advantages.max()))
            adaptive = weights @ np.array(experts)/weights.sum()
            stack = [p[0]-p[1]-(base[0]-base[1]) for p in experts[1:]]
            own = price_features(bars, changes, i) + stack
            cross = own + peers(symbol, bar.day, history)
            current = [p/100 for p in combine(counts, groups)['rates']]
            if i == len(bars)-1:
                yield None, None, base, current, adaptive, stack, own, cross
                break
            # The outcome is read only after all forecasts and features are fixed.
            change = changes[i+1]
            outcome = 0 if change > 0 else 1 if change < 0 else 2
            yield bars[i+1].day, outcome, base, current, adaptive, stack, own, cross
            losses = np.array([brier(p, outcome) for p in experts])
            advantages = (0.5**(1/252))*advantages + losses[0]-losses
        if i == len(bars)-1:
            break
        for key in ['all'] + [key for keys in groups.values() for key in keys]:
            counts[key].add(changes[i+1])


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -40, 40)))


def logistic(train, y, test, penalty=.2):
    """Ridge logistic regression. Standardization and clipping use training data only."""
    center, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-10] = 1
    def transform(x):
        return np.column_stack((np.ones(len(x)), np.clip((x-center)/scale, -4, 4)))
    x = transform(train)
    coef = np.zeros(x.shape[1])
    reg = np.eye(len(coef))*(penalty*len(train))
    reg[0, 0] = 0
    for _ in range(12):
        p = sigmoid(x @ coef)
        hessian = x.T @ ((p*(1-p))[:, None]*x) + reg
        step = np.linalg.solve(hessian, x.T @ (p-y) + reg @ coef)
        coef -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return sigmoid(transform(test) @ coef)


def predict(records):
    dates, y, base, current, adaptive, stack, own, cross = map(np.asarray, zip(*records))
    # First feature row corresponds to signal day 200, outcome day 201.
    start = WARMUP-200
    preds = {'base': base[start:], 'current': current[start:], 'adaptive': adaptive[start:]}
    for name, features in [('stack', stack), ('own', own), ('short', own),
                           ('cross', cross), ('cross_short', cross)]:
        up = []
        for t in range(start, len(y), REFIT):
            begin = max(0, t-WARMUP) if name in ('short', 'cross_short') else 0
            labels = y[begin:t]
            known = labels != 2
            up.extend(logistic(features[begin:t][known], (labels[known] == 0).astype(float),
                               features[t:t+REFIT]))
        flat = preds['base'][:, 2]
        up = np.array(up)
        preds[name] = np.column_stack(((1-flat)*up, (1-flat)*(1-up), flat))
    preds['mix'] = np.mean([preds[k] for k in preds if k not in REFS], axis=0)
    dates, y = dates[start:], y[start:]
    target = np.eye(3)[y]
    losses = {k: ((p-target)**2).sum(axis=1)/2 for k, p in preds.items()}
    early = dates < TEST
    winner = min(CANDIDATES, key=lambda k: losses[k][early].mean())
    preds['selected'] = preds[winner]
    losses['selected'] = losses[winner]
    return dates, y, preds, losses, winner


def study():
    data = {s: load_bars(DATA/f'{s}.csv') for s in NAMES}
    history = {s: ([b.day for b in bars], returns(bars)) for s, bars in data.items()}
    results = {}
    for market, symbols in MARKETS.items():
        calendar = load_elections(DATA, market)
        for symbol in symbols:
            records = list(observations(data[symbol], market, calendar, symbol, history))
            results[symbol] = predict(records)
            print(symbol, len(records), flush=True)
    return results


def comparisons(results, lag=20):
    tests = {}
    for symbol, (dates, _, _, losses, _) in results.items():
        mask = (dates >= TEST) & (dates <= LAST[symbol])
        for k in MODELS:
            for ref in REFS:
                diffs = (losses[ref]-losses[k])[mask]
                tests[symbol,k,ref] = paired_test(diffs.tolist(), lag)
    return tests, holm({key: v[2] for key, v in tests.items()})


def auc(y, score):
    """Rank probability that an up day scores above a non-up day, half credit for ties."""
    up = score[y == 0]
    other = np.sort(score[y != 0])
    if not len(up) or not len(other):
        return float('nan')
    return (np.searchsorted(other, up, 'left') + np.searchsorted(other, up, 'right')).mean()/(2*len(other))


def report(results):
    lines = []
    def put(*strings):
        lines.extend(strings)

    def table(headers, records):
        put('', '| '+' | '.join(headers)+' |', '| --- |'+' ---: |'*(len(headers)-1))
        for record in records:
            put('| '+' | '.join(map(str, record))+' |')
        put('')

    tests, pvalues = comparisons(results)
    masks = {s: (dates >= TEST) & (dates <= LAST[s]) for s, (dates, *_) in results.items()}

    def skill(s, k, mask, ref='base'):
        loss = results[s][3]
        if not mask.any():
            return '자료 없음'
        return f'{1-loss[k][mask].mean()/loss[ref][mask].mean():+.3%}'

    def passes(s, k):
        return all(tests[s,k,ref][0] > 0 and pvalues[s,k,ref] < .05 for ref in REFS)

    def diagnostic(s, k):
        _, y, preds, _, _ = results[s]
        y, p = y[masks[s]], preds[k][masks[s]]
        return (NAMES[s], {**REFS, **MODELS}[k], f'{p[:,0].mean():.2%}', f'{(y==0).mean():.2%}',
                f'{int((p[:,1]>p[:,0]).sum())}/{len(y)}', f'{(p.argmax(axis=1)==y).mean():.2%}',
                f'{auc(y,p[:,0]):.3f}')

    qualified = [NAMES[s]+' '+MODELS[k] for s in results for k in MODELS if passes(s,k)]
    reversals = sum(losses[w][masks[s]].mean() > losses['base'][masks[s]].mean()
                    for s, (_, _, _, losses, w) in results.items())
    n = sum(int(mask.sum()) for mask in masks.values())
    put('# 다음 거래일 종합 방향 확률 추가 연구', '',
        f'**두 비교 기준을 모두 유의하게 앞선 후보**  {", ".join(qualified) or "없음"}', '',
        f'2017년부터 2026년 12월 국내 28일·미국 24일 마감까지 지수별로 다음 거래일의 종가 방향을 예측한 {n:,}건을 비교했다. '
        '같은 날짜의 두 지수는 각각 한 건이며 지수별로 따로 검정했다. [이전 분석](ANALYSIS.md)에서 이미 살펴본 기간이므로 탐색적 재검증이다.',
        '', f'2016년 말까지 성과가 가장 좋았던 후보는 이후 {reversals}개 지수에서 시장 누적 빈도보다 오차가 커졌다. '
        '이 결과만으로 차트의 기존 가중치를 재설정하지 않았다.',
        '', '## 현재 종합 확률이 실제로 구별한 것', '',
        '하락 우세는 하락 확률이 상승 확률보다 엄격히 큰 날이다. 적중률은 세 방향 중 가장 큰 확률을 고른 결과로 동률이면 상승을 우선한다. '
        'AUC는 실제 상승일의 상승 확률이 비상승일보다 높게 매겨지는 비율이다. 동점은 절반으로 세며 0.5가 무작위 순위에 해당한다. '
        '상승 우세가 많더라도 순위를 구별할 수 있으므로 적중률과 AUC를 함께 확인한다.')
    table(['지수','모형','평균 상승 예측','실제 상승','하락 우세','적중률','상승 AUC'],
          [diagnostic(s,k) for s in results for k in ('base','current','adaptive','selected','mix')])
    put('### 현재 종합식이 부여한 상승 확률별 실제 결과', '',
        '고정 구간별 평균 예측과 실제 상승률을 비교했다. [확률 보정 점검](https://scikit-learn.org/stable/modules/calibration.html)용 기술 통계다. '
        '구간 경계는 하한을 포함하며 표본이 없는 구간은 생략했다.')
    bins = []
    for s, (_, y, preds, _, _) in results.items():
        up = preds['current'][:,0]
        group = np.searchsorted([.50,.52,.54,.56], up, side='right')
        for j, label in enumerate(['50% 미만','50~52%','52~54%','54~56%','56% 이상']):
            m = masks[s] & (group == j)
            if m.any():
                bins.append((NAMES[s],label,int(m.sum()),f'{up[m].mean():.2%}',f'{(y[m]==0).mean():.2%}'))
    table(['지수','예측 구간','건수','평균 예측','실제 상승'], bins)
    put('## 어떤 방법이 오차를 줄였나', '',
        '방향별 확률과 실제 결과의 제곱 오차 합을 2로 나눈 브라이어 점수를 사용했다. '
        '개선율은 1 − 후보 점수 / 비교 기준 점수다. **양수는 오차 감소**를 의미한다. 적중률의 퍼센트포인트 차이와 구분한다.')
    for ref in REFS:
        put('', '### '+REFS[ref]+' 대비 개선율')
        keys = (['current'] if ref == 'base' else []) + list(MODELS)
        table(['방법',*NAMES.values()], [({**REFS, **MODELS}[k],*[skill(s,k,masks[s],ref) for s in results]) for k in keys])
    put('### 과거 성과로 모형을 골랐을 때', '',
        '각 지수에서 첫 1,260개 결과를 모은 뒤 2016년 말까지의 순차 평가 오차가 가장 작았던 후보를 고정했다. '
        '그 이후에는 선택을 바꾸지 않고 계수만 갱신했다. 아래는 각 기간의 시장 누적 빈도 대비 개선율이다.')
    table(['지수','과거 1위','2016년까지','2017~2021','2022~2026','2017~2026 전체'],
          [(NAMES[s], MODELS[w],skill(s,w,d<TEST),skill(s,w,masks[s] & (d<date(2022,1,1))),
            skill(s,w,masks[s] & (d>=date(2022,1,1))),skill(s,w,masks[s])) for s,(d,_,_,_,w) in results.items()])
    put('## 검증 설계', '',
        '- **비교 기준**은 마감일까지 확정된 종가 등락의 누적 분포와 차트의 기존 종합식이다. 기존 종합은 소수 첫째 자리까지 동일하게 재현한다. 각 지수에 실제로 기록된 거래일을 사용한다.',
        '- **성과 가중 평균**은 시장 누적 분포와 일곱 조건군을 각각 하나의 예측기로 둔다. 매일 관측한 시장 대비 브라이어 점수 개선분을 반감기 252거래일로 누적한다. 다음 날에는 누적 개선분의 2배를 지수함수로 변환해 합이 1이 되도록 가중치를 정한다. 초기 가중치는 동일하다.',
        '- **조건군 확률 회귀**는 각 조건군의 상승률과 하락률 차이에서 시장의 같은 차이를 뺀 값 7개를 사용한다. 각 시점에 당시까지의 표본만 사용해 입력값을 만들었다. '
        '결측 조건군은 시장 누적 확률로 대체한다.',
        '- **지표 회귀**는 위 7개 입력에 1·5·20·60·200일 일간 수익률 합을 변동폭과 기간 제곱근으로 나눈 값, 시가 갭, 고저 범위 내 종가 위치, 거래량 변화율, 지난 20일 일간 수익률의 제곱평균제곱근과 이를 이용한 절대수익률 비율, 당일 수익률을 추가한다. '
        '시가 갭은 변동폭으로 나누며 거래량은 직전 20일 평균과 비교한다. 결측 가격·거래량 지표는 중립값 0으로 둔다.',
        '- **타 지수 포함**은 나머지 세 지수의 최근 일간 수익률과 5일간 일간 수익률 합을 √5로 나눈 값을 추가한다. '
        '한국 마감 시 미국 자료는 현지 전날까지만, 미국 마감 시 한국 자료와 같은 국가의 다른 지수는 해당 날짜까지 쓴다. '
        '가격이 없거나 기준일보다 7일 넘게 오래된 경우 입력값은 0이다. 실제 발표 지연 및 사후 시세 정정은 재현하지 못한다.',
        '- **회귀 학습**은 [L2 규제 로지스틱 회귀](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)다. '
        '첫 200거래일은 지표 준비에 쓰며 1,260번째 등락 결과가 확인된 날 처음 학습한 뒤 63거래일마다 다시 적합한다. '
        '전체 누적 또는 직전 최대 1,260개 결과 중 보합을 제외한다. 훈련 구간 평균·표준편차로 변환하고 ±4로 제한한다. '
        '평균 로그 손실에 0.1 × 기울기 제곱합을 더해 최소화한다. 상승과 하락 확률에 1 − 누적 보합률을 곱해 세 방향으로 환산한다.',
        '- **후보 균등 평균**은 성과 가중 평균과 회귀 다섯 가지의 확률을 같은 비중으로 합친다. 가중치 반감기, 학습 구간과 규제 강도는 연구용 고정값이다.',
        '', '## 통계 검정', '',
        f'지수별 일간 브라이어 점수 차이에 [Newey–West 표준오차](https://www.statsmodels.org/stable/generated/statsmodels.stats.sandwich_covariance.cov_hac.html) '
        f'(시차 20일, 양측 정규 근사)를 적용했다. 이번 연구의 {len(tests)}개 비교에 [Holm 보정](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html)을 적용했다. '
        '시장 누적과 현재 종합 양쪽에 대해 오차가 줄고 두 보정 p가 모두 0.05 미만일 때만 개선으로 판정한다. '
        '차이는 기준 점수 − 후보 점수에 1,000을 곱했다. 95% 구간은 개별 비교 기준이다.')
    for s in results:
        put('### '+NAMES[s])
        detail = []
        for k in MODELS:
            for ref in REFS:
                avg, se, prob = tests[s,k,ref]
                detail.append((MODELS[k], REFS[ref], f'{avg*1000:+.3f}',
                               f'{(avg-1.96*se)*1000:+.3f} ~ {(avg+1.96*se)*1000:+.3f}',
                               f'{prob:.4f}', f'{pvalues[s,k,ref]:.4f}'))
        table(['후보','기준','차이','95% 구간','원 p','보정 p'], detail)
    put('## 이후 자료 추적', '',
        '국내 2026년 12월 28일, 미국 12월 24일 마감 이후의 결과는 위의 과거 검정에서 분리한다. 시세를 추가한 뒤 재실행하면 2016년까지 고른 후보의 성과가 아래에 따로 집계된다. '
        '기존 자료가 정정되면 과거 시점도 재계산된다. 과거의 확정 예측을 보관한 실시간 검증은 아니다.')
    table(['지수','추가 평가 건수','시장 누적 대비','현재 종합 대비'],
          [(NAMES[s],int((d>LAST[s]).sum()),skill(s,w,d>LAST[s]),skill(s,w,d>LAST[s],'current'))
           for s,(d,_,_,_,w) in results.items()])
    put('NumPy가 설치된 환경에서 저장소 루트의 `python3 -B -m scripts.research_direction`으로 재생성한다. 실제 차트와 자동 갱신에는 영향을 주지 않는다.')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    (ROOT/'DIRECTION.md').write_text(report(study()), encoding='utf-8')
