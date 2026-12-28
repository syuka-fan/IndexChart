"""Index-specific next-close ranking study. Run python3 -m scripts.research_auroc."""

from bisect import bisect_left, bisect_right
from datetime import date

import numpy as np

from scripts.research_direction import (
    DATA, LAST, MARKETS, NAMES, ROOT, TEST, WEIGHTS, auc, load_bars, load_elections,
    observations, returns,
)

SPLIT = date(2022, 1, 1)
TARGET = .70
CLOSE = {'current': '현재 종합', 'relative': '시장 대비 조건 점수', 'short': '순위 회귀 3년',
         'long': '순위 회귀 10년', 'tree': '트리 부스팅', 'blend': '혼합 순위'}
MORNING = {'peer': '해외 등락 평균', 'overnight': '해외 순위 회귀',
           'joint': '국내외 순위 회귀', 'boost': '국내외 트리', 'average': '개장 전 혼합'}


def overnight_features(other, kr, close_day, target_day):
    """Only for the separate pre-open experiment. Half-open calendar intervals."""
    boundary = bisect_left if kr else bisect_right
    values = []
    for dates, bars, changes in other:
        first = max(1, boundary(dates, close_day))
        end = boundary(dates, target_day)
        if end <= first:
            values.append([0.]*5)
            continue
        ret = 100*(bars[end-1].close/bars[first-1].close-1)
        avg = np.mean(np.abs(changes[max(1,first-20):first])) if first > 1 else 1.
        scale = max(.25, avg)
        intraday = sum(100*(b.close/b.open-1) for b in bars[first:end] if b.open)
        values.append([ret, intraday, ret/scale, intraday/scale, np.sign(ret)])
    return np.array(values).ravel()


def pair_rank(x, y, test):
    """Ridge pairwise squared loss over all up vs non-up pairs via sufficient statistics."""
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.
    train = np.clip((x-center)/scale, -4, 4)
    pos, neg = train[y == 0], train[y != 0]
    if not len(pos) or not len(neg):
        return np.zeros(len(test))
    a, b = pos.mean(axis=0), neg.mean(axis=0)
    diff = a-b
    gram = (pos-a).T @ (pos-a)/len(pos) + (neg-b).T @ (neg-b)/len(neg)
    gram += np.outer(diff, diff) + np.eye(len(diff))
    w = np.linalg.solve(gram, diff)
    return np.clip((test-center)/scale, -4, 4) @ w


def boost(x, y, test):
    """Squared-error boosting with depth-two trees and train-only quantile splits."""
    thresholds = np.quantile(x, [.1, .25, .5, .75, .9], axis=0)
    data = np.vstack((x, test))
    masks = (data[None, :, :] > thresholds[:, None, :]).transpose(0, 2, 1)
    masks = np.ascontiguousarray(masks.reshape(-1, len(data)), dtype=float)
    n = len(y)
    score = np.zeros(len(data))
    target = (y == 0).astype(float)
    target -= target.mean()

    def split(node, residual):
        use = node[:n]
        count = use.sum()
        if count < 120:
            return [node]
        left = masks[:, :n] @ use
        right = count-left
        total = residual @ use
        partial = masks[:, :n] @ (residual*use)
        gain = partial**2/(left+40)+(total-partial)**2/(right+40)-total**2/(count+40)
        gain[(left < 60) | (right < 60)] = -1
        j = gain.argmax()
        if gain[j] <= 0:
            return [node]
        return [node*masks[j], node*(1-masks[j])]

    for _ in range(24):
        residual = target-score[:n]
        for branch in split(np.ones(len(data)), residual):
            for leaf in split(branch, residual):
                score += .08*(residual @ leaf[:n])/(leaf[:n].sum()+40)*leaf
    return score[n:]


def scores(dates, y, current, relative, x, overnight):
    """Each prediction block uses labels resolved by its first signal close."""
    start = np.searchsorted(dates, TEST)
    out = {'current': current[start:], 'relative': relative[start:],
           'peer': overnight[start:, [0, 5]].mean(axis=1)}
    pool = np.column_stack((x, overnight))
    for key, inputs, size, fit in [
        ('short', x, 756, pair_rank), ('long', x, 2520, pair_rank),
        ('tree', x, 2520, boost), ('overnight', overnight, 2520, pair_rank),
        ('joint', pool, 2520, pair_rank), ('boost', pool, 2520, boost),
    ]:
        out[key] = np.concatenate([fit(inputs[max(0,t-size):t], y[max(0,t-size):t], inputs[t:t+63])
                                   for t in range(start, len(y), 63)])
    out['blend'] = (out['short']+out['long']+4*out['tree'])/3
    out['average'] = (out['overnight']+out['joint']+4*out['boost'])/3
    return dates[start:], y[start:], out


def closing_vector(cross, changes, i, signal):
    lags = changes[i-4:i]
    season = [int(signal.weekday() == k) for k in range(5)]
    return cross + lags + season + [int(signal.day >= 25), int(signal.day <= 5)]


def extract(data, symbol):
    kr = symbol in MARKETS['kr']
    market = 'kr' if kr else 'us'
    other = MARKETS['us' if kr else 'kr']
    history = {s: ([b.day for b in bars], returns(bars)) for s, bars in data.items()}
    overseas = [(history[s][0], data[s], history[s][1]) for s in other]
    bars = data[symbol]
    calendar = load_elections(DATA, market)
    records = observations(bars, market, calendar, symbol, history)
    rows = []
    for i, (day, y, _, current, _, stack, _, cross) in enumerate(records, start=200):
        signal = bars[i].day
        # The stack order follows WEIGHTS. The market baseline has already been removed.
        relative = sum(w*z for w, z in zip(WEIGHTS.values(), stack))
        x = closing_vector(cross,history[symbol][1],i,signal)
        pre = overnight_features(overseas, kr, signal, day)
        rows.append((day, y, current[0], relative, x, pre))
    return tuple(map(np.asarray, zip(*rows)))


def run():
    data = {s: load_bars(DATA/f'{s}.csv') for s in NAMES}
    results = {}
    for s in data:
        results[s] = scores(*extract(data, s))
        print(s, len(results[s][0]), flush=True)
    return results


def choose(results, methods):
    validation = {}
    for symbol, (days, y, predictions) in results.items():
        mask = days < SPLIT
        validation[symbol] = {k: auc(y[mask], predictions[k][mask]) for k in methods}
    common = max(methods, key=lambda k: np.mean([v[k] for v in validation.values()]))
    local = {s: max(v, key=v.get) for s, v in validation.items()}
    return validation, common, local


def intervals(y, paths, seed, repetitions=2000, block=20):
    """Paired circular block bootstrap, keeping trading days aligned across candidates."""
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = []
    for _ in range(repetitions):
        starts = rng.integers(n, size=(n+block-1)//block)
        idx = ((starts[:, None]+np.arange(block)) % n).ravel()[:n]
        if not (y[idx] == 0).any() or not (y[idx] != 0).any():
            continue
        draws.append([auc(y[idx], x[idx]) for x in paths])
    samples = np.array(draws)
    return np.quantile(np.column_stack((samples[:,0], samples[:,0,None]-samples[:,1:])),
                       [.025, .975], axis=0).T


def measure(results, methods):
    valid, common, local = choose(results, methods)
    rows = {}
    for i, (symbol, (days, y, p)) in enumerate(results.items()):
        test = (days >= SPLIT) & (days <= LAST[symbol])
        k = local[symbol]
        keys = [k, 'current', common]
        if methods == MORNING:
            keys.append('peer')
        ci = intervals(y[test], [p[key][test] for key in keys], 719+i)
        years = []
        for year in range(2022, 2027):
            subset = test & np.array([t.year == year for t in days])
            years.append(auc(y[subset], p[k][subset]))
        rows[symbol] = dict(key=k, validation=valid[symbol], n=int(test.sum()),
                            auc={key: auc(y[test], value[test]) for key, value in p.items()},
                            years=years, ci=ci)
    return common, rows


def report(results):
    lines = []
    def put(*strings):
        lines.extend(strings)

    def table(columns, rows):
        put('', '| '+' | '.join(map(str, columns))+' |', '| --- |'+' ---: |'*(len(columns)-1))
        for row in rows:
            put('| '+' | '.join(map(str, row))+' |')
        put('')

    def span(bounds):
        return f'{bounds[0]:.3f} ~ {bounds[1]:.3f}'

    put('# 지수별 다음 거래일 방향 판별력', '',
        '목표는 모든 거래일을 포함해 다음 종가가 직전 종가보다 높은 날을 구별하는 것이다. '
        '[AUROC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)는 상승일과 비상승일을 한 날씩 골랐을 때 상승일의 점수가 더 높은 비율이다. '
        '동점은 절반으로 세고 보합은 비상승에 포함했다. 순위 점수 0.70은 70% 적중률을 의미하지 않는다.',
        '', '## 평가 규칙', '',
        '- 2017~2021년 AUROC가 가장 높은 후보를 각 지수에 따로 배정했다. 공통 방식은 같은 기간 네 지수 AUROC의 단순 평균이 가장 높은 기법이다. '
        '공통 방식도 학습 자료와 계수는 지수별로 독립적이다.',
        '- 2022년부터 한국 2026년 12월 28일, 미국 12월 24일까지 후보 선택을 고정했다. '
        '순위 회귀와 트리는 63거래일 단위로 직전까지의 자료만 사용해 다시 학습한다. 기존 차트는 원래의 일별 계산을 재현했다. '
        '초기 분석에서 이 기간을 이미 살펴봤으므로 완전히 새로운 미래 표본은 아니다.',
        '- 구간은 같은 거래일 인덱스로 20거래일씩 이어 붙인 원형 블록 부트스트랩 2,000회의 2.5·97.5 백분위수다. '
        '모형 선택과 재학습은 다시 하지 않은 개별 비교 구간이다. 다중비교 보정이 없고 선택 불확실성을 포함하지 않는다.',
        '- 두 시점의 정보 범위가 다르다. 마감 점수에는 다음 날의 시세나 날짜를 입력하지 않는다. '
        '개장 전 점수는 해외 후속 시세가 도착했다는 가정으로 별도 계산한다. 상승 가능성의 순위이며 확률로 보정한 값은 아니다.')
    for methods, title in [(CLOSE,'기존과 같은 마감 시점'), (MORNING,'별도 실험 · 다음 개장 전')]:
        common, stats = measure(results, methods)
        put('', '## '+title,'')
        if methods == MORNING:
            put('한국은 한국 마감일 이상 다음 한국 거래일 미만의 미국 현지 거래일을 사용한다. '
                '미국은 미국 마감일 초과 다음 미국 거래일 이하의 한국 현지 거래일을 사용한다. '
                '상대 시장이 휴장이면 신규 입력을 0으로 두고 해당 날도 평가했다. '
                '미국 자료는 뉴욕 정규장 종료 후 수집한다. 과거 시점의 실제 발표 지연까지 재현한 결과는 아니다.', '')
        hits = [NAMES[s] for s,r in stats.items() if r['auc'][r['key']] >= TARGET]
        supported = [NAMES[s] for s,r in stats.items() if r['ci'][0,0] >= TARGET]
        put(f'공통 선택은 **{methods[common]}**이다. 지수별 선택 결과에서 0.70 이상인 지수는 {", ".join(hits) or "없음"}. '
            f'95% 구간 하한까지 0.70 이상인 지수는 {", ".join(supported) or "없음"}.')
        table(['지수','건수','선택 모형','선택 기간','평가 기간','95% 구간','기존 마감','공통 방식'],
              [(NAMES[s],r['n'],methods[r['key']],f"{r['validation'][r['key']]:.3f}",
                f"{r['auc'][r['key']]:.3f}",span(r['ci'][0]),f"{r['auc']['current']:.3f}",
                f"{r['auc'][common]:.3f}") for s,r in stats.items()])
        put('### 지수별 선택의 차이', '',
            '양수는 지수별 선택이 우세한 경우다. 같은 방법이 선택되면 차이는 0이다.')
        references = [('기존 마감','current'), ('공통 방식',common)]
        if methods == MORNING:
            references.append(('해외 등락 평균','peer'))
        table(['지수','비교 대상','차이','차이 95% 구간'],
              [(NAMES[s],label,f"{r['auc'][r['key']]-r['auc'][key]:+.3f}",span(r['ci'][j]))
               for s,r in stats.items() for j,(label,key) in enumerate(references,1)])
        put('### 연도별 AUROC')
        table(['지수',*range(2022,2027)], [(NAMES[s],*[f'{v:.3f}' for v in r['years']]) for s,r in stats.items()])
        put('### 후보별 선택 기간 / 평가 기간 AUROC', '', '슬래시 앞의 값만 선택에 사용했다.')
        table(['모형',*NAMES.values()], [(label,*[f"{r['validation'][k]:.4f} / {r['auc'][k]:.4f}"
                                                 for r in stats.values()]) for k,label in methods.items()])
    put('## 모형과 한계','',
        '- 기존 종합은 화면의 반올림된 상승 확률이다. 시장 대비 조건 점수는 기존 7개 그룹의 상승·하락 빈도 차이에서 시장의 차이를 뺀 뒤 기존 상대 가중치로 더한다. 표본이 없는 그룹의 기여는 0이다.',
        '- 마감 입력은 [종합 방향 연구](DIRECTION.md)의 타 지수 포함 지표에 최근 4개 시차별 수익률, 마감 요일, 월초·월말 여부(5일 이하, 25일 이상)를 추가했다. '
        '상대국 신규 종가는 개장 전 후보에서만 쓴다. 이때 각 해외 지수의 누적 등락률, 장중 등락률 합, 두 값을 이전 20일 평균 절대등락률로 나눈 값, 등락 부호를 추가한다. '
        '해외 등락 평균은 새로 마감한 해외 두 지수의 누적 등락률을 단순 평균한다.',
        '- 순위 회귀는 모든 상승·비상승 쌍의 입력 차이에 선형 가중치를 곱한 값이 1에 가까워지도록 평균 제곱 손실과 가중치 제곱합을 최소화한다. '
        '훈련 자료로 표준화해 ±4에서 자른다. 학습 구간은 3년형 756일, 나머지 최대 2,520거래일이다. '
        '트리는 훈련 자료의 10·25·50·75·90 백분위에서 깊이 2로 분기해 잔차를 24회 학습한다. '
        '혼합은 두 선형 점수와 4배한 트리 점수의 평균이다.',
        '- 지수별 선택은 같은 후보 중 과거 성적으로 정한 방법이다. 각 지수에 진정한 최적 모형이 있다는 보장은 없다. '
        '평가 기간 결과로 다시 고르거나 기준일을 바꾸면 추가 검증이 필요하다. 기존 가중치와 차트 생성 과정은 수정하지 않는다.',
        '', 'NumPy 환경에서 `python3 -B -m scripts.research_auroc`으로 재생성한다.')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    (ROOT/'AUROC.md').write_text(report(run()), encoding='utf-8')
