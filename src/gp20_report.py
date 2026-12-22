from gp20_fit import out
import pandas as pd
import numpy as np
from analysis_ranking_value import _korean_font
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import base64

assert _korean_font()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':11})
def read(name):
    return pd.read_csv(out/(name+'.csv'))
s=read('summary')
p=read('archived_pairs')
r=read('reps')
ar=read('archived_summary')
m=read('paired')
assert len(m)==63*368 and len(r)==300
assert not m.duplicated(['mode','rep','coverage','draw','pack']).any()
assert np.allclose(m.relative_pct,100*(m.V5/m.V10-1))
assert np.allclose(m[m.coverage==1].relative_pct,0)
assert np.allclose(m[m.coverage==.5].cell_cycles_saved,215)
fig,ax=plt.subplots(1,2,figsize=(11.6,4.8),layout='constrained')
blue,orange='#006e6b','#b9491c'
for mode,label,c,mark in [('posterior','미래 곡선 재추출',blue,'o'),('refit','학습 셀 재분할',orange,'s')]:
    g=s[s['mode']==mode]
    ax[0].plot(g.coverage*100,g.relative_pct,marker=mark,label=label,color=c,lw=2.2)
    v=r[(r['mode']==mode)&(r.coverage==.5)]
    ax[1].scatter(v.rep+1,v.relative_pct,color=c,marker=mark,s=37,alpha=.85,label=label)
    ax[1].axhline(v.relative_pct.mean(),color=c,ls='--',lw=1.2)
for a in ax:
    a.axhline(0,color='#455666',lw=.9)
    a.grid(axis='y',alpha=.18)
ax[0].set(title='이력 보유율별 평균',xlabel='이력을 아는 셀 비율 (%)',ylabel='10회 대비 5회 정책의 누적 용량 차이 (%)',xticks=[0,25,50,75,100],ylim=(-.5,6.8))
ax[1].set(title='이력 보유율 50% · 점선은 20회 평균',xlabel='반복 번호',xticks=[1,5,10,15,20],ylim=(-3,7),ylabel='누적 용량 차이 (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.suptitle('이력이 없는 셀의 진단을 10회에서 5회로 줄인 효과',fontsize=15)
fig.savefig(out/'history.png',dpi=180)
plt.close(fig)
def tbl(x,cols):
    y=x.copy()
    y.columns=cols.split()
    return '<div>'+y.to_html(index=False,border=0,float_format=lambda z:f'{z:+.2f}' if z<0 else f'{z:.2f}')+'</div>'
def pic(path):
    return base64.b64encode((out/path).read_bytes()).decode()
v=p[p.coverage==.5]
pack=v.groupby('pack')[['B10','gain5','rel_B10','rel_A10']].mean().reset_index()
a=s[s.coverage==.5].copy()
a['mode']=a['mode'].map(dict(posterior='GP 재추출',strict='입고 용량 1회차만 사용',refit='학습 셀 재분할'))
by=s[s['mode']=='refit'].copy()
by.coverage*=100
grid=read('grid_summary') if (out/'grid_summary.csv').exists() else None
gridblock='' if grid is None else '<h2>보조 실험　이력이 전혀 없는 경우</h2>'+tbl(grid,'진단사이클 10회대비(%) 승수(20회) 순위상관')+'<p>학습 셀 재분할 20회 기준이다. 6~9사이클은 5사이클 간격으로 측정한 용량을 구간 안에서 비례 배분했다. 본문 5회와 10회에는 이 근사를 쓰지 않았다.</p>'
html=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SSBT | 5회와 10회 진단 비교</title>
<style>body{{font:16px/1.75 -apple-system,'Malgun Gothic',sans-serif;max-width:990px;margin:4% auto;padding:0 4%;word-break:keep-all;color:#1d3549}}b,small{{color:#007568}}h1,h2{{line-height:1.4;letter-spacing:-.04em}}h2{{margin-top:2em;border-top:2px solid #18736a;padding-top:14px}}div{{overflow:auto}}img,table{{width:100%}}table{{border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}th,td{{padding:8px;text-align:right;border-bottom:1px solid #dfe8ee}}th{{background:#e4f4f1}}td:first-child,th:first-child{{text-align:left}}</style>
<small>SSBT　/　추가 검증　/　Deep Sorting 86셀</small>
<h1>이력이 없는 셀도 5사이클에서 진단을 끝낼 수 있을까?</h1>
<p><b>이력 보유율 50%에서 5회 정책은 기존 이력 우선 10회 정책보다 평균 누적 용량이 2.01% 높았다.</b> 기존과 같은 30개 이력 조합 중 네 팩 평균으로 25개 조합에서 앞섰다. 실제 회수 재고에 적용하기 전에는 별도 재고 검증이 필요하다.</p>
<p>두 정책 모두 이력이 있는 43개 셀은 입고 용량과 사용 이력으로 수명을 예측한다. 나머지 43개만 GP에 넣을 때 1~5회 측정치를 쓸지 1~10회까지 쓸지 바꿨다. 각 방법에서 예측 수명순으로 팩을 재구성하고 실제 미래로 채점했다.</p>
<h2>01　같은 재고와 같은 이력 마스크에서 비교</h2>
<p>팀 Stage 5-2 방식에 맞춰 20번 예측한 로그 수명 중앙값을 평균한 뒤 한 번 정렬했다. 앞의 두 수치 열은 입고 용량순 배정 대비 개선율이고, 뒤의 두 열은 각각 기존 이력 우선 정책 및 전수 진단 정책 대비 직접 계산한 상대차다. 각 조합에서 비율을 구한 뒤 평균했다.</p>
{tbl(pack,'직렬수 기존10회(%) 신규5회(%) 기존10회대비(%) 전수10회대비(%)')}
<p>이력 보유율 50%에서 전 셀 진단량은 645 → 430셀·사이클로 33.3% 줄었다. 이력 미보유 셀에 한정하면 430 → 215셀·사이클이다. 입고 이후 추가 215셀·사이클은 전부 생략한다. 방전 용량을 0.48A 또는 2.4A로 나눠 추정한 절감량은 86셀당 약 292.3채널·시간이다. 충전과 휴지는 제외했다.</p>
<h2>02　반복 방법이 달라져도 개선되는가?</h2>
<img alt="이력 보유율별 효과와 50%에서 반복별 비교" src="data:image/png;base64,{pic('history.png')}">
{tbl(a[['mode','relative_pct','wins','min','max']],'비교법 5회상대차(%) 승수(20회) 최저(%) 최고(%)')}
<p>반복마다 배정하고 30개 조합과 네 팩 크기의 상대차를 평균했다. 위의 예측 통합 방식과 집계 순서가 다르다. 재추출 20회는 같은 학습 결과를 공유한다. 재분할도 같은 86셀을 다시 쓰므로 독립 표본 20개로 해석할 수 없다.</p>
<p>재분할에서 나타난 +1.65% 중 약 +1.49%는 5회 정책의 배정을 고정한 채 진단으로 소모하는 수명만 바꾼 차이였다. 나머지 약 +0.16%는 두 배정을 모두 10회 정책의 진단량으로 채점한 차이다. 이 분해는 비교 순서에 따라 달라질 수 있다.</p>
<h2>03　이력 보유율과 진단 비용</h2>
{tbl(by[['coverage','relative_pct','wins','total_cycle_pct','hours_saved']],'보유율(%) 재분할평균(%) 승수(20회) 총진단량절감(%) 절감채널시간')}
<p>보유율 25·50·75%는 각각 30개 조합, 양 끝은 각 1개 조합이다. 100%에서 두 정책은 동일하므로 모두 동률이다.</p>
{gridblock}
<h2>04　재현 범위와 제한</h2>
<ul><li>팀의 고정 5-fold, 안쪽 5-fold conformal 보정, 셀당 200개 궤적, 반복 0~19를 적용했다. 5회와 10회는 동일한 난수열로 짝지었다. 5회에서 저율 측정점은 1회차 하나다.</li>
<li>기존 입고 용량은 6회차 측정값이다. 이력이 없는 5회 GP에는 이 값을 넣지 않았다. 이력이 있는 셀에서도 1회차 용량만 쓰도록 바꾼 민감도 검증을 별도로 수행했다.</li>
<li>학습 셀 재분할 20회는 선행 탐색과 같은 비보정 GP를 사용했다. 각 분할에서 이력 모델도 다시 학습했다. 셀별 예측은 학습에 쓰지 않은 폴드에서 얻었다.</li>
<li>기존표의 10회 정책과 이번 재계산의 368개 조합·팩 중 315개가 0.000001%p 이내에서 일치했다. 나머지의 원인은 확정하지 못했다. 최대 차이는 2.12%p이고 50% 보유율에서 평균 개선율 차이는 0.046%p다. 같은 환경에서 두 정책을 다시 계산한 통합 결과는 +1.97%였다.</li>
<li>평가 지표는 누적 팩 용량이다. 수명순 정렬을 사용했으며 Stage 6의 적응형 배정 루프는 포함하지 않았다.</li></ul></html>"""
(out/'report.html').write_text(html,encoding='utf-8')
