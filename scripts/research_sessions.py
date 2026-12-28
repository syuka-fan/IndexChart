"""Session-aware AUROC study. Run scripts.rank_inputs first, then this module."""

import csv
from bisect import bisect_left, bisect_right
from datetime import date
from hashlib import sha256

import numpy as np

from scripts import research_auroc as old
from scripts.rank_inputs import CACHE, SOURCES
from scripts.research_direction import logistic

TARGET = .80
CLOSE = {'previous_close': '기존 마감 연구', 'close_lr': '마감 회귀', 'close_rank': '마감 순위'}
PRE = {'previous_pre': '기존 개장 전 연구', 'split': '갭·장중 분리', 'foreign': '해외 확장',
       'recent': '해외 확장 3년', 'residual': '중복 제거', 'two_stage': '수익률 분해',
       'nonlinear': '트리', 'blend': '혼합'}
OPEN = {'gap': '당일 시가 갭', 'open_model': '시가 갭과 해외 정보'}
LONDON = 'london'


class Series:
    def __init__(self, days, opens, closes=None):
        self.days = days
        self.opens = np.asarray(opens, dtype=float)
        if closes is None:
            return
        close = np.asarray(closes)
        self.close = close
        prior = np.r_[close[0], close[:-1]]
        op = np.where(np.isfinite(self.opens), self.opens, prior)
        self.gap = 100*np.log(op/prior)
        self.body = 100*np.log(close/op)
        self.ret = self.gap+self.body

    @classmethod
    def load(cls, name, directory=CACHE):
        with (directory/f'{name}.csv').open(encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        return cls([date.fromisoformat(r['date']) for r in rows],
                   [float(r['open']) for r in rows],
                   [float(r['close']) for r in rows] if rows[0]['close'] else None)

    def between(self, begin, end, left_closed):
        """Returns observed in [begin,end) for KR or (begin,end] for US."""
        bound = bisect_left if left_closed else bisect_right
        lo, hi = max(1, bound(self.days, begin)), bound(self.days, end)
        if hi <= lo:
            return [0.]*4
        scale = max(.25, np.mean(abs(self.ret[max(1,lo-20):lo])) if lo>1 else 1.)
        gap, body = self.gap[lo:hi].sum(), self.body[lo:hi].sum()
        return [gap, body, gap/scale, body/scale]

    def london(self, begin, end, proxy):
        # A sensitivity check only. No same-day foreign close or target open is used.
        j = bisect_right(self.days, end)-1
        if j < 1 or self.days[j] != end or self.days[j-1] > begin:
            return [0., 0.]
        op_change = 100*np.log(self.opens[j]/self.opens[j-1])
        start = bisect_left(proxy.days, self.days[j-1])-1
        finish = bisect_right(proxy.days, begin)-1
        if start < 0 or finish <= start:
            return [0., 0.]
        prior_return = 100*np.log(proxy.close[finish]/proxy.close[start])
        return [op_change, op_change-prior_return]


def session_features(symbol, series, previous, signal, day=None):
    kr = symbol in old.MARKETS['kr']
    local = old.MARKETS['kr' if kr else 'us']
    peers = old.MARKETS['us' if kr else 'kr']
    extra = ('ewy','sox') if kr else ('n225','hsi')
    domestic = [z for s in local for z in series[s].between(previous,signal,False)]
    lagged = [z for s in (*peers,*extra) for z in series[s].between(previous,signal,kr)]
    if day is None:
        return domestic+lagged, None, None
    fresh = [z for s in (*peers,*extra) for z in series[s].between(signal,day,kr)]
    compact = [domestic[0]+domestic[1],domestic[1],fresh[0],fresh[1],fresh[4],fresh[5],
               fresh[8],fresh[9],fresh[12],fresh[13]]
    return domestic+lagged, domestic+fresh, compact


def session_data(symbol, series, base):
    dates, y, _, _, x, _ = base
    kr = symbol in old.MARKETS['kr']
    own = series[symbol]
    rows = []
    for day, features in zip(dates,x):
        t = bisect_left(own.days, day)
        signal = own.days[t-1]
        previous = own.days[t-2]
        lag, full, compact = session_features(symbol, series, previous, signal, day)
        at_close = [*lag,*features[:5],*features[11:18]]
        london = [] if kr else (series['cspx'].london(signal,day,series['sp500'])+
                                series['cndx'].london(signal,day,series['ixic']))
        # Future local prices below are labels only, except in the post-open diagnostic.
        rows.append((at_close,full[:16],full,compact,london,
                     own.gap[t],own.body[t]))
    return tuple(map(np.asarray,zip(*rows)))


def adjusted(train, test):
    """Remove the predictable part of overseas moves using prior home returns."""
    def regress(data):
        return np.column_stack((np.ones(len(data)),data[:,:2]))
    a = regress(train)
    beta = np.linalg.solve(a.T@a+np.eye(3),a.T@train[:,2:])
    return train[:,2:]-a@beta, test[:,2:]-regress(test)@beta


def decompose(x, gap, body, test):
    """Fit separate conditional mean returns to past gaps and intraday moves."""
    center = x.mean(axis=0)
    scale = np.maximum(.05, x.std(axis=0))
    a = np.clip((x-center)/scale,-4,4)
    b = np.clip((test-center)/scale,-4,4)
    def fit(r, penalty):
        target = np.clip(r,-4,4)
        coef = np.linalg.solve(a.T@a+len(a)*penalty*np.eye(a.shape[1]),a.T@(target-target.mean()))
        return b@coef
    return fit(gap,.1)+fit(body,2.)


def predict(base, features, selected=None):
    dates,y = base[:2]
    close, split, full, compact, uk, gap, body = features
    start = np.searchsorted(dates, old.TEST)
    paths = {}
    def lr(a, labels, b):
        return logistic(a, (labels==0).astype(float), b, penalty=.04)
    def residual(a, labels, b):
        train, test = adjusted(a,b)
        return lr(train,labels,test)
    def rolling(data, model, length=2520):
        chunks = []
        for t in range(start,len(data),63):
            history = slice(max(0,t-length),t)
            train = data[history]
            test = data[t:t+63]
            if model is decompose:
                chunks.append(decompose(train,gap[history],body[history],test))
            else:
                chunks.append(model(train,y[history],test))
        return np.concatenate(chunks)

    if selected in (None, 'foreign', 'blend'):
        paths['foreign'] = rolling(full,lr)
    if selected in (None, 'two_stage'):
        paths['two_stage'] = rolling(compact,decompose)
    if selected in (None, 'blend'):
        paths['residual'] = rolling(compact,residual)
        paths['nonlinear'] = rolling(full,old.boost)
        paths['blend'] = (paths['foreign']+paths['residual']+paths['nonlinear']+.5)/3
    if selected:
        return paths[selected]
    paths['close_lr'] = rolling(close,lr)
    paths['close_rank'] = rolling(close,old.pair_rank)
    paths['split'] = rolling(split,lr)
    paths['recent'] = rolling(full,lr,756)
    if uk.shape[1]:
        paths[LONDON] = rolling(np.column_stack((full,uk)),lr)
    # Explicitly separate the diagnostic which observes the target session open.
    paths['gap'] = gap[start:].copy()
    paths['body_actual'] = body[start:].copy()
    paths['open_model'] = rolling(np.column_stack((gap,full)),lr)
    return dates[start:],y[start:],paths


def run():
    data = {s: old.load_bars(old.DATA/f'{s}.csv') for s in old.NAMES}
    series = {s: Series([b.day for b in bars],[b.open for b in bars],[b.close for b in bars])
              for s,bars in data.items()}
    series.update({k:Series.load(k) for k in SOURCES})
    results, previous = {}, {}
    for symbol in data:
        base = old.extract(data,symbol)
        previous[symbol] = old.scores(*base)
        features = session_data(symbol,series,base)
        results[symbol] = predict(base,features)
        print(symbol,len(results[symbol][0]),flush=True)
    for key, candidates in [('previous_close',old.CLOSE),('previous_pre',old.MORNING)]:
        _, _, winners = old.choose(previous,candidates)
        for symbol, method in winners.items():
            results[symbol][2][key] = previous[symbol][2][method]
    return results


def report(results):
    from scripts.research_direction import NAMES
    lines = []
    def put(*text):
        lines.extend(text)

    def table(columns, values):
        put('', '| '+' | '.join(map(str,columns))+' |', '| --- |'+' ---: |'*(len(columns)-1))
        for values_row in values:
            put('| '+' | '.join(map(str,values_row))+' |')
        put('')

    masks = {s:(d >= old.SPLIT) & (d <= old.LAST[s]) for s,(d,_,_) in results.items()}
    def metric(s,k,mask=None):
        _, y, p = results[s]
        if mask is None:
            mask = masks[s]
        return old.auc(y[mask],p[k][mask])

    def span(bounds):
        return f'{bounds[0]:.3f} ~ {bounds[1]:.3f}'

    def better(winners):
        return ', '.join(NAMES[s] for s,k in winners.items() if metric(s,k) >= TARGET) or '없음'

    _,_,close = old.choose(results,CLOSE)
    _,_,pre = old.choose(results,PRE)
    put('# 해외 시장 정보와 다음 거래일 방향 판별력', '',
        '예측 대상은 이전 종가보다 다음 종가가 높은지다. 보합은 비상승에 포함한다. '
        'AUROC는 상승일과 비상승일을 하나씩 고를 때 상승일에 더 높은 점수를 준 비율로, 동점은 절반을 인정한다. '
        '점수를 확률로 보정하거나 매매 성과를 검증한 실험은 아니다.', '',
        f'**AUROC {TARGET:.2f} 이상인 지수**', '',
        f'- 직전 마감 기준 — {better(close)}',
        f'- 다음 개장 전 기준 — {better(pre)}', '',
        '두 시점 모두 다음 거래일 종가를 예측한다. 목표 달성 여부는 해당 거래일 시가가 공개되기 전에 사용 가능한 자료로만 평가한다.', '',
        '지수별로 2017~2021년 AUROC가 가장 높은 후보를 고정했다. 2022년부터 국내 2026년 12월 28일, 미국 12월 24일까지 '
        f'{sum(int(m.sum()) for m in masks.values()):,}건을 평가했다. 지수 간 날짜가 겹쳐도 각각 한 건이다. 예측하기 어려운 날이나 해외 휴장일도 포함했다. '
        '[이전 연구](AUROC.md)에서 평가 기간을 이미 관찰했으므로 탐색적 재검증이다.',
        '', '## 다음 개장 전', '',
        '이전 연구에서 선택했던 각 지수의 개장 전 모형과 같은 거래일에 비교했다. 주가 방향의 순위와 모형 간 차이에 대해 '
        '20거래일 원형 블록을 같은 순서로 재표집한 2,000회 부트스트랩의 95% 구간을 제시한다. 각 구간은 후보 선택을 고정한 개별 비교이며 다중 비교 보정은 하지 않았다.')
    comparison = []
    for i,(s,(days,y,p)) in enumerate(results.items()):
        m = masks[s]
        k = pre[s]
        ci = old.intervals(y[m],[p[k][m],p['previous_pre'][m]],seed=1800+i)
        before, after = metric(s,'previous_pre'), metric(s,k)
        comparison.append((NAMES[s],int(m.sum()),PRE[k],f'{before:.3f}',f'{after:.3f}',span(ci[0]),
                           f'{after-before:+.3f}',span(ci[1])))
    table(['지수','건수','선택 모형','이전','이번','이번 95% 구간','차이','차이 95% 구간'],comparison)
    put('### 어떤 부분을 구별했나', '',
        '같은 개장 전 점수로 세 결과를 따로 비교했다. 시가는 첫 번째와 두 번째 진단의 정답에만 사용했다. '
        '시가 갭은 시가가 전일 종가보다 높은지, 장중 방향은 종가가 당일 시가보다 높은지다. 목표 판정에는 마지막 열만 사용한다.')
    rows = []
    for s,(_,_,p) in results.items():
        m = masks[s]
        score = p[pre[s]][m]
        rows.append((NAMES[s],*[f'{old.auc(p[key][m]<=0,score):.3f}' for key in ('gap','body_actual')],
                     f'{metric(s,pre[s]):.3f}'))
    table(['지수','시가 갭','장중 방향','전일 대비 종가'],rows)
    put('시가 갭 방향과 종가 방향은 다른 문제다. 두 구간의 AUROC를 평균해 전체 AUROC를 얻을 수 없다.',
        '', '### 개장 전 모형의 연도별 결과')
    table(['지수',*range(2022,2027)],[(NAMES[s],*[f'{metric(s,pre[s],masks[s] & (years==yr)):.3f}'
          for yr in range(2022,2027)]) for s,(days,_,_) in results.items()
          for years in [np.array([d.year for d in days])]])
    put('## 직전 마감 기준', '',
        '이 시점에는 다음 개장 전까지 추가로 마감할 해외 일봉은 사용할 수 없다. 이전 마감 연구에서 선택한 방식도 후보에 포함했다.')
    table(['지수','선택 모형','이전 마감 연구','이번 마감 결과'],
          [(NAMES[s],CLOSE[k],f'{metric(s,"previous_close"):.3f}',f'{metric(s,k):.3f}') for s,k in close.items()])
    put('## 별도 시점 진단', '',
        '실제 시가를 본 뒤의 두 점수는 당일 시가에 이미 포함된 방향 정보를 활용한다. 마감·개장 전 모형의 후보에 넣지 않았다. '
        '런던 시가 실험 역시 일봉만으로 실제 첫 체결 시각을 검증할 수 없어 미국 개장 전 모형 선택에서 제외했다.')
    table(['지수','시가 갭만 사용','시가 갭과 해외 정보','런던 시가 추가 가정'],
          [(NAMES[s],*[f'{metric(s,k):.3f}' if k in p else '해당 없음' for k in (*OPEN,LONDON)])
           for s,(_,_,p) in results.items()])
    put('## 모든 후보의 선택 기간 / 평가 기간 AUROC', '',
        '슬래시 왼쪽만 선택에 사용했다. 3년형은 최근 756건, 나머지 신규 후보는 최대 2,520건을 학습하고 63거래일마다 갱신했다. '
        '학습에는 해당 예측 블록의 첫 거래일 직전까지 결과가 확인된 자료만 썼다.')
    table(['후보',*NAMES.values()],[(label,*[f'{metric(s,k,d<old.SPLIT):.4f} / {metric(s,k):.4f}'
          for s,(d,_,_) in results.items()]) for k,label in {**CLOSE,**PRE}.items()])
    put('## 계산과 자료 시점', '',
        '- 각 일봉을 전일 종가에서 시가까지와 시가에서 종가까지의 로그수익률로 나눴다. 해외 일봉이 여러 개이면 합산하고, '
        '이전 20거래일 평균 절대등락률로 나눈 값도 함께 넣었다. 해외 일봉이 없는 구간은 0이다.',
        '- 한국의 개장 전 입력은 직전 한국 거래일 날짜부터 예측일 전날까지 마감한 미국 S&P 500·나스닥·EWY·SOX다. '
        '미국은 직전 미국 거래일 다음 날부터 예측일 당일까지 마감한 코스피·코스닥·닛케이 225·항셍을 사용했다. '
        '마감 모형은 이 구간을 한 거래일 앞당겼다. 과거 실시간 제공 지연과 사후 정정은 확인할 수 없다.',
        '- 갭·장중 분리는 기존 네 지수를, 해외 확장은 상기 해외 자료를 추가한 규제 로지스틱 회귀다. '
        '중복 제거는 훈련 구간에서 해외 변동을 자국 대표 지수의 직전 등락으로 회귀한 잔차를 입력한다. '
        '수익률 분해는 시가 갭과 장중 수익률을 각각 과거 자료로 추정해 더하며 장중 모형을 더 강하게 규제한다. '
        '트리는 [이전 연구](AUROC.md)의 부스팅 구현이다. 혼합은 해외 확장, 중복 제거, 트리 점수에 0.5를 더해 보정한 값을 같은 비중으로 합친다.',
        '- 마감 회귀와 마감 순위는 같은 국가의 직전 두 지수, 그때까지의 해외 움직임, 모멘텀과 기존 조건군 점수를 사용한다. '
        '런던 참고 실험은 [CSPX](https://www.ishares.com/uk/individual/en/products/253743/ishares-core-s-p-500-ucits-etf-fund)와 '
        '[CNDX](https://www.ishares.com/uk/individual/en/products/253741/ishares-nasdaq-100-ucits-etf-cndx)의 시가 간 변동에서 '
        '이미 알려진 미국 지수 변동을 뺀 값도 포함했다.',
        '- [EWY](https://www.ishares.com/us/products/239681/ishares-msci-south-korea-etf)는 미국에 상장된 한국 주식 ETF다. '
        '미국 자료는 뉴욕 정규장 종료 후 수집하며 수집 지연 시 실제 반영 시각은 달라질 수 있다.',
        '', '## 재현', '',
        '저장소 루트에서 아래 명령을 실행한다. 첫 명령은 공개 시세를 로컬 캐시에 기록하고, 둘째 명령은 NumPy로 보고서를 다시 생성한다. '
        '원본 지수 CSV와 기존 차트, 자동 갱신 설정은 변경하지 않는다. 시세 출처의 과거 값이 바뀌면 결과도 달라질 수 있다.',
        '', '```sh','python3 -B -m scripts.rank_inputs','python3 -B -m scripts.research_sessions','```')
    sources = []
    for k,(ticker,_) in SOURCES.items():
        days = Series.load(k).days
        checksum = sha256((CACHE/f'{k}.csv').read_bytes()).hexdigest()[:16]
        url = ticker.replace('^','%5E')
        sources.append((f'[{ticker}](https://finance.yahoo.com/quote/{url}/history/)',days[0],days[-1],len(days),checksum))
    table(['추가 자료','시작','마지막','행 수','SHA-256 앞 16자리'],sources)
    return '\n'.join(lines).rstrip('\n')+'\n'


if __name__ == '__main__':
    (old.ROOT/'SESSIONS.md').write_text(report(run()),encoding='utf-8')
