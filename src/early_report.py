"""Create the early-diagnosis comparison from early_ridge.py outputs."""
import base64
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_ranking_value import _korean_font
root=Path(__file__).resolve().parents[1]
out=root/'results/early_ridge'
d=pd.read_csv(out/'summary.csv')
u=pd.read_csv(out/'inventories.csv')
s=pd.read_csv(out/'refits.csv')
if set(d.model)!={'1C','S7b','GP'}:raise ValueError('run early_ridge first')
gp=pd.read_csv(out/'gp_refits.csv')
assert len(gp)==120
gp['model']='GP'
s=pd.concat([s,gp],ignore_index=True)
for ix,r in d[d.model=='GP'].iterrows():
    y=gp[(gp.n==r.n)&(gp['pack']==r['pack'])].vs10
    d.loc[ix,['refit_mean','refit_p05','refit_win']]=[y.mean(),y.quantile(.05),100*(y>0).mean()]
assert len(u)==24*4*101 and len(s)==20*6*2*4+120
a=pd.read_csv(root/'data/processed/cycle_summary_v2.csv').query('cyc<=10')
hours=(a.q/np.where(a.type=='rpt',.48,2.4)).groupby(a.cyc).mean().cumsum()
b=d.groupby(['model','n']).mean().reset_index()
b['hours']=b.n.map(hours)
b['time_saved']=100*(1-b.hours/hours[10])
b['refit_wins']=b.apply(lambda r:(s[(s.model==r.model)&(s.n==r.n)].groupby('seed').vs10.mean()>1e-8).sum() if 5<=r.n<10 else np.nan,axis=1)
b.drop(columns='pack').to_csv(out/'averages.csv',index=False)
assert _korean_font()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.right':False,'axes.spines.top':False,'font.size':11})
fig,ax=plt.subplots(1,2,figsize=(11.8,4.8),layout='constrained')
for i,(key,label,c) in enumerate([('vs10','팀 기본 분할','#006b63'),('refit_mean','분할 변경 20회 평균','#c45720')]):
    x=b.query("model=='1C' and n>=5")
    ax[0].bar(x.n+(i-.5)*.36,x[key],.34,color=c,label=label)
ax[0].axhline(0,color='#64748b',lw=1)
ax[0].set(title='1C 리지  |  학습 셀 분할에 따른 결과',ylabel='같은 모델 10사이클 대비 누적 용량 차이 (%)',ylim=(-4.2,1.7))
for m,label,c in [('1C','1C 리지','#006b63'),('GP','궤적 GP 시범','#c45720'),('S7b','팀 특징 리지','#475b9d')]:
    x=b[(b.model==m)&(b.n>=5)]
    ax[1].plot(x.n,x.rho,'o-',lw=2,color=c,label=label)
ax[1].set(title='수명 순위를 얼마나 잘 맞혔나',ylabel='Spearman 순위 상관계수',ylim=(.3,.86))
for p in ax:
    p.set(xticks=range(5,11),xlabel='완료한 진단 사이클 수')
    p.legend(loc='upper center',ncol=len(p.lines) if p==ax[1] else 2,frameon=False,fontsize=9)
    p.grid(axis='y',alpha=.15)
fig.savefig(out/'early.png',dpi=180)
fig,axs=plt.subplots(1,2,figsize=(11.4,4.9),layout="constrained",sharey=True)
for ax,m,nn in zip(axs,['1C','GP'],[20,5]):
    sample=s[s.model==m].groupby(['seed','n']).vs10.mean().unstack()
    xx=b[(b.n>=5)&(b.model==m)]
    ax.axhline(0,color='#677585',lw=1)
    ax.plot(xx.n,xx.vs10,'o--',lw=1.5,color='#177a79',label='팀 기본 분할')
    ax.plot(xx.n,xx.refit_mean,'s-',lw=2.5,color='#bb4617',label=f'재분할 {nn}회 평균')
    for seed,row in sample.iterrows():
        ax.scatter(row.index+(seed-(nn-1)/2)*.3/nn,row.values,s=14,color='#8396af',alpha=.55,zorder=1)
    ax.set(title='1C 특징 리지' if m=='1C' else '팀 특징 기반 궤적 GP',xticks=range(5,11),xlabel='진단 사이클 수')
    ax.legend(frameon=False,fontsize=9,loc='lower left')
    ax.grid(axis='y',alpha=.12)
axs[0].set_ylabel('같은 모델 10사이클 대비 누적 용량 차이 (%)')
axs[0].set_ylim(bottom=axs[0].get_ylim()[0]-3)
fig.suptitle('86셀 · 네 팩 크기 평균   |   회색 점은 각 재분할 결과',fontsize=13)
fig.savefig(out/'compare.png',dpi=170)
def table(df,cols):
    x=df.copy()
    x.columns=cols.split()
    return '<div>'+x.to_html(index=False,float_format=lambda v:f'{v:.2f}',na_rep='—',border=0)+'</div>'
compare=base64.b64encode((out/"compare.png").read_bytes()).decode()
pic=base64.b64encode((out/'early.png').read_bytes()).decode()
parts=[]
for name,title in [('1C','1C 특징 리지'),('GP','궤적 GP 시범'),('S7b','팀 특징 리지')]:
    x=b[b.model==name]
    mat=d[d.model==name].pivot(index='n',columns='pack',values='vs10')
    parts.append('<h2>'+title+'</h2>'+table(x[['n','rho','vs10','quality','subset_mean','refit_mean','refit_wins','vsGP']],'사이클 ρ 기본 비용동일 64셀평균 재분할평균 재분할승수 기존GP대비')+
        '<h3>팩 크기별 차이 (%)</h3>'+table(mat.reset_index(),'사이클 4직렬 8직렬 12직렬 16직렬'))
html=f"""<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SSBT | 10사이클 전에 멈추면?</title><style>body{{font:16px/1.7 -apple-system,'Malgun Gothic',sans-serif;color:#21344d;max-width:1000px;margin:4% auto;padding:0 4%;word-break:keep-all}}h2{{margin-top:2em;border-top:2px solid #00766b;padding-top:12px}}b,small{{color:#00766b}}img,table{{width:100%}}div{{overflow:auto}}table{{border-collapse:collapse;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:7px;border-bottom:1px solid #dfe8ee}}th{{background:#e4f4f1}}tr:nth-child(even){{background:#f6f8fa}}</style>
<small>SSBT · Deep Sorting 86셀 · 탐색 분석</small><h1>10사이클 전에 멈추면 팩 성능이 나아질까?</h1>
<p><b>가장 먼저 재검증할 후보는 GP 5사이클이다.</b> 네 팩 크기 평균으로 학습 셀을 다시 나눈 다섯 번 모두 같은 방식의 GP 10사이클보다 누적 용량이 컸다. 평균 차이는 +4.64%였다. GP 6사이클도 +4.13%로 다섯 번 모두 앞섰다. 기본 분할에서는 6사이클이 더 높았다. 5와 6의 우열은 확정하기 어렵다.</p>
<p>5회에는 저율 측정이 한 번이다. GP는 다른 셀의 전체 수명과 열화 곡선을 학습하므로 이 셀의 저율 측정점 하나만으로도 다른 초기 특징과 함께 미래를 예측할 수 있다. 각 시점의 성능은 실제 86셀 자료를 재사용한 탐색 결과다.</p>
<p><b>1C 리지 8사이클의 우위는 데이터 분할에 따라 바뀌었다.</b> 1C 리지의 팀 기본 분할에서는 10사이클보다 0.68% 높았지만 학습 셀 분할을 바꾼 20회 평균은 2.07% 낮았다. 5사이클은 재분할 평균에서 0.38% 낮았고 방전 시간은 약 절반으로 줄었다. 두 결과 모두 다른 재고에서 재검증할 필요가 있다.</p>
<img alt="진단량과 팩 성능 비교" src="data:image/png;base64,{compare}"><img alt="진단량에 따른 리지 팩 성능 차이와 모델별 수명 순위 예측" src="data:image/png;base64,{pic}">
<h2>표 읽는 법</h2>
<p>기본은 팀 5-fold로 예측한 수명 순서에 따라 팩을 만들고 진단 소모를 반영한 누적 용량이다. 같은 모델 10사이클보다 높으면 양수다. 4·8·12·16직렬 각각의 상대차를 동일 가중 평균했다. 비용동일은 모든 배정을 10사이클 시점부터 채점해 배정만 비교했다. ρ는 순위 상관계수다.</p>
<p>64셀 평균은 동일한 86셀에서 100개 재고를 뽑아 재배정한 값이다. 재분할은 리지 20개, GP 5개 시드로 셀 단위 5-fold 학습을 다시 한 값이다. 승수는 그중 네 팩 평균이 같은 분할의 10사이클을 넘은 횟수다. 기존 GP 대비 열만 Stage 5-2의 gp10을 공통 분모로 쓴다. 용량 차이의 단위는 %다.</p>
{''.join(parts)}
<h2>셀당 진단 방전 시간</h2>
{table(b.query("model=='1C' and n>=5")[['n','hours','time_saved']],'사이클 시간(h) 10대비절감률(%)')}
<p>관측 용량을 0.48A 또는 2.4A로 나누어 더한 방전 시간 추정치다. 충전·휴지와 장비 운영비는 제외했다.</p>
<h2>평가 범위와 주의점</h2>
<ul><li>완료 사이클 1~n만 입력했다. 0.2C 측정은 1·6·11회다. 1C 리지는 팀 전처리대로 저율 측정 직후인 2·7회를 제외해 5~7회의 입력이 같다. 쿨롱 효율, 이완, 냉각 기울기, 용량·평균전압·전압이력·정전압 비율·저항의 평균과 변화를 썼다. 3~4회와 팀 특징 1~4회는 이용 가능한 특징만 쓴 보조 비교다.</li>
<li>팀 특징은 S7b를 시점별 재구성했다. 10사이클 입력과 리지 성능이 원본과 일치했다. 1차 사용 이력은 제외했다. 리지는 학습 폴드에서 결측 대체·표준화·강도 선택을 하고 로그 수명을 예측했다.</li>
<li>GP는 다른 훈련 셀의 열화 궤적을 이용해 팀 FPCA·GP를 재학습했다. 관측된 저율 측정점까지만 고정하고 셀당 200개 미래 수명의 중앙값을 사용했다. 한 번의 샘플링 묶음이며 예측구간 재보정은 생략했다. 재분할 시 GP는 5회 다시 학습했다.</li>
<li>5사이클 간격의 0.2C 용량을 해당 구간의 대표값으로 쓰는 기존 채점 규약을 확장했다. 8회에서 멈추면 6~10회 구간 중 2회분만 남긴다. 6~9회 점수는 직접 측정한 미래 용량이 아니다. 5·10회는 기존 채점기와 대조했다.</li>
<li>실제 미래는 훈련 및 사후 채점에만 사용했다. Stage 6의 기대값 최적화·중단 루프를 재실행한 결과가 아니다. 이번 비교는 수명 정렬 방식으로 통일했다. 재고와 분할을 반복 사용했고 모델·시점 후보가 많아 최적 시점을 확정할 수 없다.</li></ul></html>"""
(out/'report.html').write_text(html,encoding='utf-8')
print(b.query('n>=5')[['model','n','rho','vs10','vsGP','subset_mean','refit_mean','refit_wins']].round(3).to_string(index=False))
