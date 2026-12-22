"""Build a portable Korean handoff using paired, same-denominator comparisons."""
import pandas as pd
import numpy as np
from pathlib import Path
import base64
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_ranking_value import _korean_font
root=Path(__file__).resolve().parents[1]
res=root/'results'
out=res/'short_gp'
s=pd.read_csv(out/'summary.csv')
d=pd.read_csv(out/'paired.csv.gz')
o=pd.read_csv(res/'gp20/paired.csv')
g=pd.read_csv(res/'gp20/grid.csv')
rho=pd.read_csv(out/'rho.csv')
assert len(d)==61*92*5*4 and len(s)==100
assert not d.duplicated(['mode','rep','coverage','draw','pack','n']).any()
assert set(d['mode'])=={'pooled','posterior','refit','strict'}
low=d.query("mode=='refit' and coverage==0").rename(columns={'rep':'seed'})[['seed','pack','n','V']]
assert np.allclose(low.query('n==5').sort_values(['seed','pack']).V,g.query('n==5').sort_values(['seed','pack']).V)
grid=pd.concat([low[low.n<5],g[['seed','pack','n','V']]])
grid=grid.join(grid[grid.n==5].set_index(['seed','pack']).V.rename('ref'),on=['seed','pack'])
grid['diff']=100*(grid.V/grid.ref-1)
rank=pd.concat([rho.query("mode=='refit' and n<5")[['n','rho']],g[['n','rho']]]).groupby('n').rho.mean()
rep=grid.groupby(['n','seed'])['diff'].mean().unstack()
alln=pd.DataFrame({'mean':rep.mean(axis=1),'wins':(rep>1e-8).sum(axis=1),'median':rep.median(axis=1),'rho':rank})
alln.to_csv(out/'all_budgets.csv')
grid.to_csv(out/'grid_vs5.csv',index=False)
print(alln.round(3))
# Rebase B10 against B5 at the individual draw level, never negate a mean percentage.
key=['mode','rep','coverage','draw','pack']
ten=o[(o['mode']!='pooled')|(o.rep==20)].copy()
ten.loc[ten['mode']=='pooled','rep']=-1
ten['n']=10
ten['relative_pct']=100*(ten.V10/ten.V5-1)
long=pd.concat([x[key+['n','relative_pct']] for x in (d,ten)])
r=long.groupby(['mode','coverage','rep','n']).relative_pct.mean().reset_index()
summ=r.groupby(['mode','coverage','n']).relative_pct.agg(['mean','min','max',lambda v:(v>1e-8).sum()])
summ.columns=['mean','min','max','wins']
summ.to_csv(out/'mixed_vs5.csv')
comparison=summ.loc['refit']['mean'].unstack().drop(index=1.)
print(comparison.round(3))
def get(mode,c):
    return s[(s['mode']==mode)&(s.coverage==c)].set_index('n').sort_index()
def paired(c):
    a=get('posterior',c); b=get('refit',c)
    return pd.DataFrame(dict(fixed=a.relative_pct,w1=a.wins,refit=b.relative_pct,w2=b.wins,saved=a.discharge_pct))
print(paired(.5).round(3))
assert _korean_font()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':11})
fig,axes=plt.subplots(1,2,figsize=(12,4.9),layout='constrained',sharey=True)
for ax,c in zip(axes,[0,.5]):
    for i,(mode,label,color) in enumerate([('posterior','고정 분할 · 곡선 재추출','#00766a'),('refit','학습 셀 재분할','#ba531d')]):
        q=get(mode,c).loc[1:4]
        x=q.index.to_numpy()+(i-.5)*.39
        ax.bar(x,q.relative_pct,.36,color=color,label=label)
        for u,v in zip(x,q.relative_pct):
            ax.text(u,v+(.18 if v>=0 else -.18),f'{v:+.2f}',fontsize=9,ha='center',va='bottom' if v>=0 else 'top',color=color)
    ax.set(title='이력 없음 · 86셀 전부 GP' if not c else '이력 50% · 43셀만 GP',xlabel='이력이 없는 셀의 진단 사이클 수',xticks=range(1,5))
    ax.axhline(0,color='#344d65',lw=1)
    ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('5회 대비 누적 용량 차이 (%)')
lo,hi=axes[0].get_ylim()
axes[0].set_ylim(lo-1,max(hi+1,1.6))
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
fig.suptitle('5회보다 일찍 멈추면 어떻게 될까?   |   20회 반복 · 네 팩 크기 평균',fontsize=15)
fig.savefig(out/'short.png',dpi=180)
plt.close(fig)
fig,ax=plt.subplots(figsize=(10.5,4.6),layout='constrained')
for i,row in rep.iterrows():
    ax.scatter(i+np.linspace(-.16,.16,20),row,s=17,color='#718da4',alpha=.58,label='각 분할' if i==1 else None)
ax.axhline(0,color='#33495d',lw=1)
ax.plot(alln.index,alln['mean'],'o-',lw=2.3,color='#00766a',label='20회 평균')
ax.set(xlabel='진단 사이클 수',xticks=range(1,11),ylabel='5회 대비 누적 용량 차이 (%)',title='이력이 없는 86셀 · 동일한 학습 분할에서 1~10회 비교')
ax.grid(axis='y',alpha=.15)
ax.legend(frameon=False,ncol=2,loc='lower right')
fig.savefig(out/'all.png',dpi=175)
def image(n):
    return '<img alt="'+n+'" src="data:image/png;base64,'+base64.b64encode((out/n).read_bytes()).decode()+'">'
def table(df,cols):
    x=df.reset_index()
    x.columns=cols.split()
    return '<div>'+x.to_html(index=False,border=0,float_format=lambda x:f'{x:.2f}')+'</div>'
header="""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>SSBT | 1~10사이클 조기 진단 인수인계</title>
<style>body{max-width:1000px;margin:4% auto;padding:0 4%;font:16px/1.76 -apple-system,'Malgun Gothic',sans-serif;color:#19364d;word-break:keep-all}b,small{color:#007366}h1,h2{line-height:1.4;letter-spacing:-.04em}h2{margin-top:2em;border-top:2px solid #06716c;padding-top:14px}img,table{width:100%}div{overflow:auto}table{font-size:14px;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:7px;text-align:right;border-bottom:1px solid #dde7ed}th{background:#e5f3f1}tr:nth-child(even){background:#f7f9fb}section{background:#edf6f6;padding:12px 20px;border-radius:8px}@media print{img,table{break-inside:avoid}h2{break-after:avoid}}</style>"""
# Only the fixed-data text below describes this export.
html=header+f"""<small>SSBT　/　송치영　/　2026.12.22　/　Deep Sorting 86셀</small>
<h1>배터리 진단을 몇 사이클에서 끝낼까?</h1>
<section>KEY_FINDINGS</section>
<p>각 셀의 수명을 예측하고 긴 순서대로 4·8·12·16직렬 팩을 구성했다. 팩에서 가장 약한 셀의 용량을 수명 종료 전까지 누적해 전체 팩을 더한 값이 V다. 먼저 같은 재고·분할·팩 크기의 V를 5회 기준과 비교하고, 그 상대차를 동일 가중 평균했다. 양수면 5회보다 유리하다.</p>
<h2>01　1~4회로 더 줄였을 때</h2>
{image('short.png')}
<p>첫 번째 방법은 팀의 학습 분할을 유지하고 보정된 미래 궤적을 셀당 200개씩 20번 뽑았다. 두 번째 방법은 학습 셀을 20번 다시 나눠 매번 비보정 GP를 학습했다. 승수는 네 팩 평균에서 5회를 이긴 반복 수다. 재고가 겹치므로 독립 표본으로 해석할 수 없다.</p>
<h3>이력 없음 · 86셀 모두 GP</h3>
{table(paired(0).loc[1:4],'회차 재추출(%) 승수 재분할(%) 승수 방전시간절감(%)')}
<h3>이력 보유율 50% · 43셀에만 GP 적용</h3>
{table(paired(.5).loc[1:4],'회차 재추출(%) 승수 재분할(%) 승수 방전시간절감(%)')}
<p>이력 보유 셀은 이력과 입고 용량을 쓰고 5회 기준으로 고정했다. 30개 이력 보유 조합을 똑같이 적용했다. 방전 시간은 0.2C와 1C의 실측 용량을 각각 0.48A와 2.4A로 나누어 추정했다. 충전·휴지 시간은 제외했다.</p>
<h2>02　이력 보유율별 결과</h2>
{table(comparison.rename(index=lambda c:f'{100*c:.0f}%'),'보유율 1회 2회 3회 4회 5회 10회')}
<p>학습 셀 재분할 20회 기준, 단위는 %다. 보유율이 100%이면 GP 대상이 없어 전부 동률이다. 혼합 재고에서 6~9회는 평가하지 않았다.</p>
<h2>03　이력이 전혀 없을 때 1~10회 전체 비교</h2>
{image('all.png')}
{table(alln,'회차 평균차이(%) 승수 중앙값(%) 수명순위ρ')}
<p>5회는 기준값이므로 승수를 세지 않는다. 5·10회는 팀 원래 채점 시점이고 나머지는 5회 간격 측정값이 다섯 사이클을 대표한다고 가정했다. 실제 사이클별 저율 용량을 새로 측정한 결과는 아니다.</p>
<h2>04　5회 이전에 멈춰서 얻는 이득과 잃는 정보</h2>
{table(get('refit',.5)[['aligned_pct','life_pct','relative_pct','discharge_h_saved']].loc[1:4],'회차 배정차이(%p) 수명절감기여(%p) 순효과(%) 절감채널시간')}
<p>50% 혼합 재고에서 짧은 진단으로 정한 배정을 그대로 두고 모든 셀의 수명 시작점을 5회로 맞춰 배정 효과를 구했다. 그 후 절약한 수명을 더했다. 입고 시 이미 5회 측정이 끝나 있다면 배정 차이만 해석해야 한다.</p>
<h2>05　해석할 때 지킬 조건</h2>
<ul><li>1회에는 0.2C 측정에서 얻은 3개 특징만 있다. 2회에는 용량비, 3회에는 쿨롱 효율과 전압 이완, 4회에는 냉각 기울기가 추가된다. 5회는 같은 특징을 한 사이클 더 관측한다. 이는 진단 시점별 실제 가용 정보의 비교다.</li>
<li>5회 이전의 GP에는 미래 용량을 넣지 않았다. 팀 코드의 5회 관측 블록은 1회차 저율 측정 한 점만 고정하며 이후 첫 예측 지점은 6회차다. 이력 보유 셀은 기존의 6회차 입고 용량을 썼다. 1회차로 대체한 민감도 결과는 아래와 같다.</li>
<li>Stage 6 DFF의 중단 규칙과 별개인 수명 정렬 실험이다. 같은 86셀을 재사용했으므로 다른 재고와 화학조성에 대한 추가 검증이 필요하다.</li></ul>
{table(get('strict',.5)[['relative_pct','wins']].loc[1:4],'진단회차 첫용량사용시차이(%) 승수')}
</html>"""
(out/'handoff.html').write_text(html.replace('KEY_FINDINGS',(root/'SHORT_SUMMARY.txt').read_text()),encoding='utf-8')
