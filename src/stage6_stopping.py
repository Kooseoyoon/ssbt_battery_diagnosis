"""Replay DFF stopping decisions. No imputation between scored checkpoints."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analysis_ranking_value import _korean_font

root = Path(__file__).resolve().parents[1]
res = root/'results'
main = res/'stage5/main'
packs = (4,8,12,16)
colors = ['#d05226','#007567','#594cbb','#153d70','#ae3473']

def style():
    if not _korean_font():
        raise RuntimeError('Install a Korean font')
    plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,
                         'axes.spines.right':False,'font.size':11,'axes.edgecolor':'#a6b4c1'})

def save(df,path):
    df.to_csv(path,index=False,encoding='utf-8-sig',na_rep='NA')

def replay(x):
    x=x.sort_values('round')
    assert x.total_budget.iloc[0]==860 and x.total_budget.iloc[-1]+5*x.n_selected.iloc[-1]==3440 and (x.total_budget.diff().iloc[1:].values==5*x.n_selected.iloc[:-1].values).all()
    assert (x['round'].diff().dropna()==1).all() and (x.total_budget.diff().dropna()>0).all()
    changed=x.assign_changed.astype(str).str.lower().map({'true':1,'false':0,'1':1,'0':0})
    assert changed.notna().all()
    changed.iloc[0]=1
    tests={'S2':x.rs_q90<.05,'S2_q95':x.rs_q95<.05}
    for n,key in [(2,'S3'),(3,'S3_3round')]:
        tests[key]=(x.max_dff_candidates<.1)&(changed.rolling(n).sum()==0)
    row={f'min_{c}':x[c].min() for c in ['rs_q90','rs_q95','max_dff_candidates']}
    for key,mask in tests.items():
        row[key]=x.loc[mask,'total_budget'].iloc[0]/86 if mask.any() else np.nan
        row[key+'_round']=x.loc[mask,'round'].iloc[0] if mask.any() else np.nan
    return row

def run():
    missing = [main/f'dff_n{k}_r{r}_log.csv' for k in packs for r in range(20)
               if not (main/f'dff_n{k}_r{r}_log.csv').is_file()]
    if missing:
        raise FileNotFoundError(f'DFF 로그 {len(missing)}개 누락. 첫 누락 파일 {missing[0]}. Stage 7만 실행하려면 python src/stage7_report.py --stage7-only')
    style()
    out=res/'stage6'
    out.mkdir(exist_ok=True)
    p=pd.read_csv(main/'quickscore/points.csv')
    s=pd.read_csv(main/'quickscore/stop_rule.csv')
    rows=[]; audit=[]
    fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout='constrained')
    for k,ax in zip(packs,axes.flat):
        a=p[p.pack_size==k]
        d=a[a.method=='dff'].pivot(index='rep',columns='budget',values='R')*100
        b=s[(s.pack_size==k)&(s.method=='dff')].sort_values('rep')
        assert list(b.rep)==list(d.index)==list(range(20))
        assert np.allclose(b.R_best_true*100,d.min(axis=1))
        logs={}
        for r in d.index:
            f=main/f'dff_n{k}_r{r}_log.csv'
            if f.exists():
                logs[r]=replay(pd.read_csv(f))
                audit.append(dict(pack_size=k,rep=r,**logs[r]))
        curves=a.groupby(['budget','method']).R.mean().unstack()*100
        ax.fill_between(curves.index,curves.min(axis=1),curves.max(axis=1),color='#bed3e4',alpha=.65)
        ax.plot(curves.mean(axis=1),color='#536d83',lw=2,label='5개 방법 평균')
        ax.plot(d.mean(),color='#26384c',ls='--',label='DFF 평균')
        for i,rule in enumerate(['S1','S2','S3','fixed10','best']):
            hits=np.nan; status='observed'
            if rule=='S1': t,y=b.stop_budget,b.R_at_stop*100
            elif rule=='fixed10': t,y=np.full(20,10),d[10]
            elif rule=='best': t,y=b.best_budget_true,b.R_best_true*100
            elif len(logs)<20:
                status='logs missing'; t=y=[np.nan]
            else:
                z=pd.Series([logs[r][rule] for r in d.index])
                hits=z.count(); t=z.fillna(40)
                y=[d.loc[r,u] if u in d else np.nan for r,u in enumerate(t)]
                status='no trigger -> 40' if not hits else 'triggered; check rounds'
            tm,ym=np.mean(t),np.mean(y)
            rows.append([k,rule,len(logs),hits,tm,ym,ym-d[10].mean(),status])
            ax.scatter(tm,ym,s=[85,160,75,155,65][i],marker=['D','s','+','o','x'][i],
                       c=colors[i],label=['S1형','S2','S3','10 고정','사후 최적'][i],zorder=4+i)
        ax.set(title=f'{k}직렬',xticks=d.columns,xlim=(8,42),xlabel='셀당 평균 진단 사이클',ylabel='실제 총 손실 R (%)')
        ax.grid(axis='y',alpha=.2)
    table=pd.DataFrame(rows,columns='pack_size rule logs_available triggers mean_cycles R_pct delta_vs_10_pp status'.split())
    save(table,out/'stopping_table.csv')
    if audit:
        logs=pd.DataFrame(audit)
        save(logs,out/'round_audit.csv')
        save(logs.groupby('pack_size')[[c for c in logs if c.startswith('min_')]].describe().T.reset_index(),out/'minima.csv')
        print(logs[['S2','S3','S2_q95','S3_3round']].count())
    handles,labels=axes.flat[0].get_legend_handles_labels()
    keep=[0,1,2,5,6] if len(audit)<80 else range(7)
    fig.legend([handles[i] for i in keep],[labels[i] for i in keep],loc='outside lower center',ncol=len(keep))
    note=f'로그 {len(audit)}/80개 · S2 및 S3 검증 대기' if len(audit)<80 else '미발동 시 40사이클 적용'
    fig.suptitle('진단량에 따른 손실과 중단 시점  |  '+note+'\n띠는 방법별 평균 범위, 표식은 DFF 20회 기준',fontsize=14)
    fig.savefig(out/'fig_stopping.png',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    run()
